import os
import time
import logging
import joblib
import warnings
import numpy as np
import pandas as pd
import requests
import duckdb
import yfinance as yf
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional, Tuple, Any
from joblib import Parallel, delayed
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

# =========================================================
# ロギングと警告の設定
# =========================================================
# yfinanceの内部ログ出力を抑制してエラーログの煩雑さを抑える
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
logging.getLogger('urllib3').setLevel(logging.CRITICAL)

class ETFormatter(logging.Formatter):
    """ログのタイムスタンプを米国東部時間(ET)に近い形で出力（あるいはJST）"""
    def formatTime(self, record, datefmt=None):
        # 日本のユーザーを想定し、ログはJSTで表示
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc) + timedelta(hours=9)
        if datefmt:
            return dt.strftime(datefmt)
        else:
            return dt.isoformat(sep=" ", timespec="milliseconds")

warnings.filterwarnings("ignore")

handler = logging.StreamHandler()
handler.setFormatter(ETFormatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S,%f'))
logging.basicConfig(level=logging.INFO, handlers=[handler])
logger = logging.getLogger(__name__)

yf.set_tz_cache_location(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_us"))

# =========================================================
# Configuration
# =========================================================
class Config:
    """米国株用設定"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_PATH = os.path.join(BASE_DIR, "us_market.db")
    MODEL_PATH = os.path.join(BASE_DIR, "us_model_v2.pkl")
    HISTORY_PATH = os.path.join(BASE_DIR, "us_recommendation_history.csv")
    LINE_ACCESS_TOKEN = os.getenv("LINE_BOT_TOKEN")
    LINE_USER_ID = os.getenv("LINE_USER_ID") or "dummy"
    
    # 米国株の場合、特定のセクターや大型株（S&P500構成銘柄など）を対象にすることを推奨
    TARGET_EXCHANGES = ["NASDAQ", "NYSE", "AMEX"]
    RETRAIN_DAYS = 7
    THRESHOLD_STRICT = 0.52  # 米国株はボラティリティが高いため少し厳しめに設定
    THRESHOLD_NORMAL = 0.45
    TRAILING_STOP_ATR_MULT = 3.0  # 米国株はノイズが多いためATR倍率を少し広めに
    
    PORTFOLIO_SIZE = 1000  # 運用予算（ドルベース想定）
    RISK_PER_TRADE = 0.05
    MAX_HOLDING_DAYS = 15

    # 財務・マクロ・イベント用設定
    MACRO_TICKERS = {"10Y_Yield": "^TNX", "VIX": "^VIX", "SPY": "SPY"}
    FUNDAMENTAL_COLS = [
        "trailingPE", "priceToBook", "returnOnEquity", "revenueGrowth", 
        "earningsGrowth", "operatingMargins", "debtToEquity", "marketCap"
    ]

# =========================================================
# Feature Engineering (Unified)
# =========================================================
class FeatureFactory:
    """米国株の特性に合わせた特徴量生成"""
    
    FEATURE_COLS = [
        "SMA5", "SMA25", "SMA75", "Bias5", "Bias25", "Bias75",
        "BB_UP1", "BB_LOW1", "BB_UP2", "BB_LOW2", "VolRatio",
        "Bull", "BigBull", "BigBear", "Slope10", "Slope20", "SlopeAccel", "ret10", "RSI", "MACD_Hist",
        "ret1", "ret3", "ret5", "ret20", "atr_ratio",
        "VolVCP",
        # 追加される多角的特徴量
        # "PE_Ratio", "PB_Ratio", "ROE", "Rev_Growth", "EPS_Growth", 
        # "Op_Margin", "Debt_Equity", "Macro_VIX", "Macro_10Y", "Days_To_Earnings"
    ]

    @staticmethod
    def calculate_metrics(df: pd.DataFrame, fundamentals: Dict = None, macro_df: pd.DataFrame = None) -> pd.DataFrame:
        df = df.copy()
        close = df["Close"]
        
        for n in [5, 25, 75]:
            df[f"SMA{n}"] = close.rolling(n).mean()
            df[f"Bias{n}"] = (close - df[f"SMA{n}"]) / df[f"SMA{n}"].replace(0, np.nan)

        df["BB_MID"] = df["SMA25"]
        df["BB_STD"] = close.rolling(25).std()
        std25 = df["BB_STD"]

        df["BB_UP1"] = df["SMA25"] + std25
        df["BB_LOW1"] = df["SMA25"] - std25
        df["BB_UP2"] = df["SMA25"] + 2 * std25
        df["BB_LOW2"] = df["SMA25"] - 2 * std25

        df["VolRatio"] = df["Volume"] / df["Volume"].rolling(25).mean().replace(0, np.nan)
        for n in [1, 3, 5, 10, 20]:
            df[f"ret{n}"] = close.pct_change(n)

        vol_short = close.pct_change().rolling(10).std()
        vol_long = close.pct_change().rolling(60).std()
        df["VolVCP"] = vol_short / (vol_long + 1e-9)

        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        df["RSI"] = 100 - (100 / (1 + rs))

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["MACD_Hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

        def calc_slope(series):
            if len(series) < 10: return 0
            y = series.values
            x = np.arange(len(y))
            slope = np.polyfit(x, y, 1)[0]
            return slope / (y[-1] + 1e-9)

        df["Slope10"] = close.rolling(10).apply(calc_slope, raw=False)
        df["Slope20"] = close.rolling(20).apply(calc_slope, raw=False)
        df["SlopeAccel"] = df["Slope10"].diff()

        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - close.shift()).abs(),
            (df["Low"] - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        df["atr_ratio"] = atr / close.replace(0, np.nan)

        df["Bull"] = (close > df["Open"]).astype(int)
        df["BigBull"] = ((close - df["Open"]) / df["Open"].replace(0, np.nan) > 0.04).astype(int) # 米国株は4%以上
        df["BigBear"] = ((df["Open"] - close) / df["Open"].replace(0, np.nan) > 0.04).astype(int)

        # 財務データの統合
        if fundamentals:
            df["PE_Ratio"] = fundamentals.get("trailingPE", 0)
            df["PB_Ratio"] = fundamentals.get("priceToBook", 0)
            df["ROE"] = fundamentals.get("returnOnEquity", 0)
            df["Rev_Growth"] = fundamentals.get("revenueGrowth", 0)
            df["EPS_Growth"] = fundamentals.get("earningsGrowth", 0)
            df["Op_Margin"] = fundamentals.get("operatingMargins", 0)
            df["Debt_Equity"] = fundamentals.get("debtToEquity", 0)
            # 決算までの日数（簡易版：直近データから計算）
            df["Days_To_Earnings"] = fundamentals.get("days_to_earnings", 30)
        else:
            for col in ["PE_Ratio", "PB_Ratio", "ROE", "Rev_Growth", "EPS_Growth", "Op_Margin", "Debt_Equity", "Days_To_Earnings"]:
                df[col] = 0

        # マクロデータの統合
        if macro_df is not None and not macro_df.empty:
            df = df.join(macro_df, how="left").ffill()
        
        # カラムが存在しない、または取得失敗時のデフォルト値補完
        if "Macro_VIX" not in df.columns: df["Macro_VIX"] = 20
        if "Macro_10Y" not in df.columns: df["Macro_10Y"] = 4.0
        
        # 個別銘柄の期間中にマクロデータが欠落している場合を埋める
        df["Macro_VIX"] = df["Macro_VIX"].fillna(20)
        df["Macro_10Y"] = df["Macro_10Y"].fillna(4.0)

        df = df.replace([np.inf, -np.inf], np.nan)
        return df.dropna(subset=["SMA75", "Slope20"]).fillna(0).replace([np.inf, -np.inf], 0)

    @staticmethod
    def add_target_label(df: pd.DataFrame) -> pd.DataFrame:
        indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=5)
        future_max = df["High"].shift(-1).rolling(window=indexer, min_periods=5).max()
        future_gain = future_max / df["Close"] - 1
        
        future_min = df["Low"].shift(-1).rolling(window=indexer, min_periods=5).min()
        future_drawdown = future_min / df["Close"] - 1

        is_precursor = (df["VolRatio"] < 1.3) & (df["ret5"].between(-0.06, 0.03))
        is_trend = (df["VolRatio"].between(1.2, 2.5)) & (df["ret5"].between(0.02, 0.12)) & (df["Bias25"] < 0.15)
        
        will_breakout = (future_gain >= 0.07) # 米国株は7%上昇をターゲット
        future_close_gain = df["Close"].shift(-5) / df["Close"] - 1
        will_hold = (future_close_gain >= 0.04)
        is_clean_move = (future_drawdown > -(df["atr_ratio"] * 2.0).fillna(0.03))

        is_setup = is_precursor | is_trend
        df["Target"] = np.where(future_gain.notna(), (is_setup & will_breakout & will_hold & is_clean_move).astype(int), np.nan)
        return df

# =========================================================
# Data Management
# =========================================================
class DatabaseManager:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def _get_connection(self):
        return duckdb.connect(self.db_path)

    def update_macro_data(self):
        """マクロ経済指標（金利、VIX）を更新"""
        logger.info("マクロデータの更新中...")
        dfs = []
        for name, ticker in Config.MACRO_TICKERS.items():
            data = yf.download(ticker, period="2y", progress=False)
            if data.empty: continue
            d = data["Close"]
            # yfinanceがマルチインデックスを返す場合、DataFrameになるためSeriesに変換
            if isinstance(d, pd.DataFrame):
                d = d.iloc[:, 0]
            # FeatureFactoryが期待する名称に合わせる (例: 10Y_Yield -> Macro_10Y)
            d.name = f"Macro_{name.split('_')[0]}"
            dfs.append(d)
        macro_df = pd.concat(dfs, axis=1).ffill()
        
        with self._get_connection() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS macro (date DATE PRIMARY KEY, VIX DOUBLE, Y10 DOUBLE)")
            # DuckDBへの保存処理（省略可、ここではメモリ保持でも可）
        return macro_df

    def fetch_fundamentals(self, ticker: str) -> Dict:
        """財務データと決算予定の取得（DuckDBによるキャッシュ実装）"""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fundamentals (
                    ticker TEXT PRIMARY KEY,
                    trailingPE DOUBLE, priceToBook DOUBLE, returnOnEquity DOUBLE,
                    revenueGrowth DOUBLE, earningsGrowth DOUBLE, operatingMargins DOUBLE,
                    debtToEquity DOUBLE, days_to_earnings INTEGER, updated_at TIMESTAMP
                )
            """)
            # 30日以内のキャッシュがあればそれを利用する
            cached = conn.execute(
                "SELECT * FROM fundamentals WHERE ticker = ? AND updated_at > CURRENT_TIMESTAMP - INTERVAL 30 DAY", 
                [ticker]
            ).fetchone()
            
            if cached:
                return {
                    "trailingPE": cached[1], "priceToBook": cached[2], "returnOnEquity": cached[3],
                    "revenueGrowth": cached[4], "earningsGrowth": cached[5], "operatingMargins": cached[6],
                    "debtToEquity": cached[7], "days_to_earnings": cached[8]
                }

        # キャッシュがない、または古い場合はAPIから新規取得
        try:
            t = yf.Ticker(ticker)
            # infoとcalendarの取得（ここでレートリミットが発生しやすい）
            info = t.info if hasattr(t, 'info') else {}
            calendar = t.calendar
            days_to_earnings = 30
            if calendar is not None:
                next_event_date = None
                if isinstance(calendar, pd.DataFrame) and not calendar.empty:
                    next_event_date = calendar.iloc[0, 0]
                elif isinstance(calendar, dict) and calendar.get('Earnings Date'):
                    next_event_date = calendar['Earnings Date'][0]
                if isinstance(next_event_date, (pd.Timestamp, datetime)):
                    days_to_earnings = (next_event_date.date() - datetime.now().date()).days
            
            f_data = {
                "trailingPE": info.get("trailingPE") or 0,
                "priceToBook": info.get("priceToBook") or 0,
                "returnOnEquity": info.get("returnOnEquity") or 0,
                "revenueGrowth": info.get("revenueGrowth") or 0,
                "earningsGrowth": info.get("earningsGrowth") or 0,
                "operatingMargins": info.get("operatingMargins") or 0,
                "debtToEquity": info.get("debtToEquity") or 0,
                "days_to_earnings": days_to_earnings
            }
            
            # DBに保存（キャッシュ更新）
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO fundamentals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """, [ticker] + list(f_data.values()))
            return f_data
        except Exception as e:
            if "Too Many Requests" in str(e) or "429" in str(e):
                logger.warning(f"Rate limit exceeded for {ticker}. Skipping API call.")
            else:
                logger.warning(f"Fundamental data processing failed for {ticker}: {e}")
            return {}

    def get_market_regime(self) -> bool:
        """S&P 500で地合い判定"""
        try:
            sp500 = yf.download("^GSPC", period="150d", progress=False)
            if sp500.empty: return True
            close = sp500["Close"]
            if isinstance(close, pd.DataFrame): close = close.iloc[:, 0]
            sma75 = close.rolling(75).mean().iloc[-1]
            return close.iloc[-1] > sma75
        except Exception as e:
            logger.error(f"地合い判定エラー: {e}")
            return True

    def update_prices(self, symbols_df: pd.DataFrame):
        logger.info("DuckDB米国株価格更新開始...")
        tickers_list = symbols_df["Ticker"].tolist()
        total_tickers = len(tickers_list)
        
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prices (
                    code TEXT, date DATE, open DOUBLE, high DOUBLE, 
                    low DOUBLE, close DOUBLE, volume DOUBLE, PRIMARY KEY (code, date)
                )
            """)
            # インデックスの作成（検索高速化）
            conn.execute("CREATE INDEX IF NOT EXISTS idx_us_prices_date ON prices (date)")
            
            # --- 履歴不足の補完: 学習に必要な最低履歴(150日、推論100日より大きい)を
            # 満たさない銘柄は、固定日数ではなく必要履歴の不足で判定して2年分を取得する。
            # 上場直後で取得可能な履歴自体が150日未満の銘柄も対象になるが、
            # ON CONFLICT DO NOTHINGのため再実行しても結果は変わらない(冪等)。
            required_history = 150
            counts = dict(conn.execute(
                "SELECT code, COUNT(*) FROM prices GROUP BY code").fetchall())
            short_tickers = [t for t in tickers_list
                             if counts.get(t, 0) < required_history]
            normal_tickers = [t for t in tickers_list
                              if counts.get(t, 0) >= required_history]
            work = [(normal_tickers, "5d"), (short_tickers, "2y")]
            if short_tickers:
                logger.info(f"履歴不足のため過去データを取得: {len(short_tickers)} 銘柄")

            batch_size = 30 # 米国株は1ティッカーあたりの負荷が高いためバッチサイズを縮小
            for group_tickers, period_setting in work:
                for i in range(0, len(group_tickers), batch_size):
                    batch = group_tickers[i:i+batch_size]
                    if i % 60 == 0: # 2バッチごとに進捗を表示
                        logger.info(f"株価取得進捗: {i}/{total_tickers} 銘柄完了...")

                    try:
                        # auto_adjust=Trueを適用し、分割併合調整後の価格を取得
                        df = yf.download(
                            batch, 
                            period=period_setting, 
                            group_by="ticker", 
                            auto_adjust=True, 
                            progress=False, 
                            threads=True,
                            timeout=15 # 応答がない場合に15秒で切り上げる
                        )
                        if df is None or df.empty: continue

                        if not isinstance(df.columns, pd.MultiIndex) and len(batch) == 1:
                            df.columns = pd.MultiIndex.from_product([[batch[0]], df.columns])

                        dfs_to_insert = []
                        for ticker in batch:
                            if ticker not in df.columns.get_level_values(0): continue
                            df_s = df[ticker].dropna()
                            # yfinanceが返すAdj Close列を削除して列数をDBに合わせる
                            if "Adj Close" in df_s.columns:
                                df_s = df_s.drop(columns=["Adj Close"])
                            df_s = df_s.reset_index()
                            if df_s.empty: continue
                            df_s.columns = ["date", "open", "high", "low", "close", "volume"]
                            df_s["code"] = ticker
                            dfs_to_insert.append(df_s[["code", "date", "open", "high", "low", "close", "volume"]])
                    
                        # --- 調整基準是正: 重なる日付で既存行と新規取得のclose比が
                        # 1からずれていれば分割・配当で調整基準が変わったとみなし、
                        # その銘柄だけ2年分を再取得して既存行を置き換える。
                        # 冪等性: 置換後は重なり比が1になるため再実行で再置換しない。
                        # 古い価格の上書き防止: 再取得の最新日が既存最新日より古い場合は置換しない。
                        refresh = []
                        for df_s in dfs_to_insert:
                            code = df_s["code"].iloc[0]
                            existing = conn.execute(
                                "SELECT date, close FROM prices WHERE code = ?", [code]).df()
                            if existing.empty:
                                continue
                            m = df_s.merge(existing, on="date", suffixes=("_new", "_old"))
                            m = m[(m["close_old"] > 0) & (m["close_new"] > 0)]
                            if len(m) >= 2:
                                ratio = (m["close_new"] / m["close_old"]).median()
                                if abs(ratio - 1.0) > 1e-6:
                                    refresh.append(code)
                        for code in refresh:
                            full = yf.download(code, period="2y", auto_adjust=True,
                                               progress=False, timeout=15)
                            if full is None or full.empty:
                                continue
                            if isinstance(full.columns, pd.MultiIndex):
                                full.columns = full.columns.get_level_values(0)
                            if "Adj Close" in full.columns:
                                full = full.drop(columns=["Adj Close"])
                            full = full.dropna().reset_index()
                            full.columns = ["date", "open", "high", "low", "close", "volume"]
                            full["code"] = code
                            full = full.drop_duplicates(subset=["code", "date"], keep="last")
                            db_max = conn.execute(
                                "SELECT MAX(date) FROM prices WHERE code = ?", [code]).fetchone()[0]
                            if db_max is not None and pd.Timestamp(full["date"].max()) < pd.Timestamp(db_max):
                                continue
                            conn.execute("BEGIN TRANSACTION")
                            try:
                                conn.execute("DELETE FROM prices WHERE code = ?", [code])
                                conn.register("tmp_full", full[["code", "date", "open", "high", "low", "close", "volume"]])
                                conn.execute("INSERT INTO prices SELECT * FROM tmp_full ON CONFLICT DO NOTHING")
                                conn.unregister("tmp_full")
                                conn.execute("COMMIT")
                            except Exception:
                                conn.execute("ROLLBACK")
                                raise
                        if dfs_to_insert:
                            merged = pd.concat(dfs_to_insert).drop_duplicates(
                                subset=["code", "date"], keep="last")
                            conn.register("tmp_df", merged)
                            conn.execute("INSERT INTO prices SELECT * FROM tmp_df ON CONFLICT DO NOTHING")
                            conn.unregister("tmp_df")
                        time.sleep(2.0) # レートリミット回避のため待機時間を延長
                    except Exception as e:
                        logger.error(f"Batch processing error at index {i}: {e}")

            # --- 取得欠落の補完（詳細は _fill_price_gaps 参照）---
            # 調整基準是正の後に行うことで、補完行と既存行の調整基準をそろえる。
            self._fill_price_gaps(conn, tickers_list)

    def _trading_calendar(self):
        """S&P 500の取引日から市場カレンダーを作る。

        休場日はカレンダーに現れないため、休場日を欠落と誤認しない。
        取得に失敗した場合は空リストを返し、補完自体を行わない
        （誤った補完より、補完しない方を選ぶ）。
        """
        try:
            idx = yf.download("^GSPC", period="2y", auto_adjust=True,
                              progress=False, timeout=15)
            if idx is None or idx.empty:
                return []
            dates = pd.DatetimeIndex(idx.index).tz_localize(None).normalize()
            return sorted(set(dates))
        except Exception as e:
            logger.error(f"市場カレンダー取得エラー: {e}")
            return []

    def _fill_price_gaps(self, conn, tickers_list, max_tickers_per_run=100):
        """5日取得の窓から外れた取得欠落を検出して補完する。

        - 欠落判定: 市場カレンダーの取引日のうち、銘柄の既存期間
          （最古日〜最新日）の内側にありながらDBに無い日（内部欠落）と、
          最新日が直近5取引日より古い場合の末尾欠落。
          上場前の日付は既存期間の外なので欠落とみなさない。
        - 補完取得: 欠落区間だけを start/end で指定して取得する。
          取得期間を一律に延長しない。
        - 冪等性: ON CONFLICT DO NOTHING で挿入するため、再実行しても
          結果は変わらない。補完済みの欠落は次回検出されない。
        - 売買停止などで実際にデータが無い日は補完できない。その銘柄は
          次回も対象になり得るため、1回の実行で補完を試みる銘柄数に
          上限を設けて実行時間を bound する。
        - 選定ロジック、特徴量、ラベル、閾値、ランキングは変更しない。
        """
        calendar = self._trading_calendar()
        if len(calendar) < 10:
            return
        cal_set = set(calendar)
        # 直近5取引日は通常の5日取得で埋まるため、末尾欠落の判定から除く
        trailing_cutoff = calendar[-6]

        existing = {}
        for code, d in conn.execute(
                "SELECT code, date FROM prices").fetchall():
            existing.setdefault(code, set()).add(pd.Timestamp(d).normalize())

        targets = []  # (code, earliest_missing, latest_missing)
        for code in tickers_list:
            dates = existing.get(code)
            if not dates:
                continue  # 履歴不足は通常取得（2年分）の担当
            lo, hi = min(dates), max(dates)
            missing = [d for d in calendar
                       if lo < d < hi and d not in dates]
            if hi < trailing_cutoff:
                missing += [d for d in calendar
                            if hi < d <= trailing_cutoff and d not in dates]
            if missing:
                targets.append((code, min(missing), max(missing)))

        if not targets:
            return
        targets.sort(key=lambda t: t[1])
        logger.info(f"取得欠落の補完対象: {len(targets)} 銘柄"
                    f"（今回試行 {min(len(targets), max_tickers_per_run)} 銘柄）")

        for code, start, end in targets[:max_tickers_per_run]:
            try:
                df = yf.download(code, start=start,
                                 end=end + pd.Timedelta(days=1),
                                 auto_adjust=True, progress=False, timeout=15)
                if df is None or df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                if "Adj Close" in df.columns:
                    df = df.drop(columns=["Adj Close"])
                df = df.dropna().reset_index()
                if df.empty:
                    continue
                df.columns = ["date", "open", "high", "low", "close", "volume"]
                df["code"] = code
                df = df.drop_duplicates(subset=["code", "date"], keep="last")
                conn.register("tmp_gap", df[["code", "date", "open", "high",
                                              "low", "close", "volume"]])
                conn.execute(
                    "INSERT INTO prices SELECT * FROM tmp_gap "
                    "ON CONFLICT DO NOTHING")
                conn.unregister("tmp_gap")
                time.sleep(0.5)  # レートリミット回避
            except Exception as e:
                logger.error(f"欠落補完エラー: {e}")

    def load_all_data(self, symbols_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        tickers = symbols_df["Ticker"].tolist()
        query = "SELECT code, date, open as Open, high as High, low as Low, close as Close, volume as Volume FROM prices WHERE code IN ? AND date >= CURRENT_DATE - INTERVAL 500 DAY ORDER BY code, date"
        with self._get_connection() as conn:
            df = conn.execute(query, [tickers]).df()
        return {ticker: group.set_index("date") for ticker, group in df.groupby("code")} if not df.empty else {}

# =========================================================
# Core Screener Logic
# =========================================================
class USStockScreener:
    def __init__(self):
        self.db = DatabaseManager(Config.DB_PATH)
        self.factory = FeatureFactory()
        self.model = None

    def run(self):
        logger.info("=== 米国株スクリーニング開始 ===")
        symbols = self._load_symbols()
        is_market_good = self.db.get_market_regime()
        current_threshold = Config.THRESHOLD_STRICT if not is_market_good else Config.THRESHOLD_NORMAL
        
        # 検証専用モードでは、保存済み株価データだけを使用する
        validate_only = os.environ.get("US_SCREENER_VALIDATE_ONLY") == "1"

        if validate_only:
            logger.info("検証専用モード：株価・マクロデータの更新をスキップします")
            all_data = self.db.load_all_data(symbols)
            if not all_data:
                logger.error("検証に使用できる保存済み株価データがありません")
                return
            if not self._prepare_model(all_data):
                return
            logger.info("検証専用モード終了：推論・通知・履歴更新をスキップします")
            return

        # 通常モード：マクロ・株価データを更新
        macro_df = self.db.update_macro_data()
        self.db.update_prices(symbols)
        all_data = self.db.load_all_data(symbols)
        processed_data = self._parallel_feature_engineering(all_data, macro_df)

        if not self._prepare_model(all_data):
            return

        if os.environ.get("US_SCREENER_VALIDATE_ONLY") == "1":
            logger.info("検証専用モード：精度検証のみ実行し、推論・通知・履歴更新をスキップします")
            return

        buy_results, sell_results, max_prob = self._inference(processed_data, current_threshold)
        self._notify((buy_results, sell_results), symbols, is_market_good, max_prob)
    def _load_symbols(self) -> pd.DataFrame:
        """
        us_stocks.csv を読み込む。
        アルファベット順ではなく、売買代金（流動性）の大きい有力銘柄を優先して選択する。
        """
        path = os.path.join(Config.BASE_DIR, "us_stocks.csv")
        if not os.path.exists(path):
            logger.warning("us_stocks.csv がないため、デフォルトリストを使用します。")
            return pd.DataFrame({
                "Ticker": ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "NFLX", "AMD", "INTC"],
                "Name": ["Apple", "Microsoft", "Alphabet", "Amazon", "Tesla", "Nvidia", "Meta", "Netflix", "AMD", "Intel"]
            })
        df = pd.read_csv(path, dtype=str)
        df = df.dropna(subset=["Ticker"])
        df = df[df["Ticker"].str.match(r"^[A-Z]+$", na=False)]
        
        all_tickers = df["Ticker"].unique().tolist()
        
        # 優先的にスキャンしたい市場のリーダー銘柄
        priority_tickers = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META", "AVGO", "COST", "NFLX", "AMD", "PLTR", "SMCI"]
        
        logger.info(f"全 {len(all_tickers)} 銘柄から、売買代金に基づき有力銘柄を選別中...")
        
        try:
            # 売買代金（株価 × 出来高）を算出するため、直近のデータをバッチ取得（1銘柄ずつ取得するより100倍以上高速）
            liquidity_scores = []
            batch_size = 1000
            for i in range(0, len(all_tickers), batch_size):
                batch = all_tickers[i:i+batch_size]
                # 最小限の期間(2d)で価格と出来高を一括ダウンロード
                temp_data = yf.download(batch, period="2d", interval="1d", group_by="ticker", progress=False)
                
                for ticker in batch:
                    if ticker in temp_data.columns.get_level_values(0):
                        t_df = temp_data[ticker].dropna()
                        if not t_df.empty:
                            # 直近の売買代金をスコアとする
                            score = t_df["Close"].iloc[-1] * t_df["Volume"].iloc[-1]
                            # 優先銘柄には巨大なスコアを与えてトップに固定
                            if ticker in priority_tickers: score += 1e18 
                            liquidity_scores.append({"Ticker": ticker, "Liquidity": score})
            
            liq_df = pd.DataFrame(liquidity_scores)
            df = df.merge(liq_df, on="Ticker", how="inner")
            # 売買代金の大きい順にソート
            df = df.sort_values("Liquidity", ascending=False)
            
        except Exception as e:
            logger.warning(f"流動性による選別中にエラーが発生しました。現在の順序で続行します: {e}")

        # 解析対象を上位500銘柄に限定（API制限を回避しつつ、質の高い銘柄に絞る）
        logger.info(f"分析対象として売買代金上位 {min(500, len(df))} 銘柄を抽出しました。")
        return df.head(500)

    def _parallel_feature_engineering(self, all_data: Dict, macro_df: pd.DataFrame) -> Dict:
        """財務データとテクニカル指標の統合（進捗表示付き）"""
        logger.info(f"財務データとテクニカル指標の統合を開始... (対象: {len(all_data)} 銘柄)")
        results = []
        total = len(all_data)
        
        for i, (s, d) in enumerate(all_data.items()):
            # 100銘柄ごとに進捗をログ出力してフリーズしていないか確認可能にする
            if i % 100 == 0 and i > 0:
                logger.info(f"特徴量生成進捗: {i}/{total} 銘柄完了... (現在: {s})")
            
            # AIはテクニカル26特徴量のみ使用
            # 財務APIへの不要なアクセスを停止
            res = self._feature_worker(s, d, None, None)
            if res:
                results.append(res)
            
            # Rate Limit対策: 大量銘柄を処理する場合のAPI負荷軽減
            # APIエラーを回避するため、待機時間は維持しつつ少し短縮
            if total > 20:
                time.sleep(0.05) 

        processed_data = {r[0]: r[1] for r in results if r is not None}
        logger.info(f"統合完了。有効銘柄数: {len(processed_data)}")
        return processed_data

    def _feature_worker(self, symbol, df, fundamentals=None, macro_df=None):
        if len(df) < 100: return None

        # --- 米国市場時間（ET）に基づいたノイズ判定 ---
        # UTCから米国東部時間（ET）を算出（通常-5時間、夏時間-4時間だが簡易的に-5で判定、またはUTCで判定）
        now_utc = datetime.now(timezone.utc)
        # 米国市場開場は 14:30 UTC (冬) または 13:30 UTC (夏)
        # 寄り付き直後の30分間（ノイズ期間）に実行された場合、当日データを除外して前日までの確定足で分析
        
        # 直近のデータが「今日」のものであるか確認
        latest_date = df.index[-1]
        if isinstance(latest_date, pd.Timestamp):
            latest_date = latest_date.date()

        # 市場が開いている時間帯（現地9:30-10:00）に実行された場合の暫定処理
        # 14:30 UTC = 9:30 ET (冬) / 13:30 UTC = 9:30 ET (夏)
        if (13 <= now_utc.hour <= 15) and (latest_date == now_utc.date()):
             # 寄り付き直後の不安定な足を除去し、前日までの確定データで推論
             df = df.iloc[:-1]

        feat_df = self.factory.calculate_metrics(df, fundamentals, macro_df)
        return (symbol, feat_df.iloc[-1]) if len(feat_df) > 10 else None

    def _prepare_model(self, all_data: Dict) -> bool:
        """
        AIモデルの準備。
        特徴量の変更や、一定期間の経過、またはモデルが存在しない場合に再学習を行います。
        """
        def train_worker(symbol, df):
            # 学習には最低150日分のデータが必要
            if len(df) < 150: return None
            feat_df = self.factory.calculate_metrics(df)
            feat_df = self.factory.add_target_label(feat_df)
            if len(feat_df) < 50: return None

            # 検証用：5営業日後の実際の終値騰落率
            feat_df["FutureReturn5"] = (
                feat_df["Close"].shift(-5) / feat_df["Close"] - 1
            )

            cols = self.factory.FEATURE_COLS + ["Target", "FutureReturn5"]

            # ===== 学習目標の条件別診断（検証専用）=====
            if validate_only:
                indexer = pd.api.indexers.FixedForwardWindowIndexer(
                    window_size=5
                )

                future_max = (
                    feat_df["High"].shift(-1)
                    .rolling(window=indexer, min_periods=5)
                    .max()
                )

                future_min = (
                    feat_df["Low"].shift(-1)
                    .rolling(window=indexer, min_periods=5)
                    .min()
                )

                future_gain = future_max / feat_df["Close"] - 1
                future_drawdown = future_min / feat_df["Close"] - 1

                is_precursor = (
                    (feat_df["VolRatio"] < 1.3)
                    & feat_df["ret5"].between(-0.06, 0.03)
                )

                is_trend = (
                    feat_df["VolRatio"].between(1.2, 2.5)
                    & feat_df["ret5"].between(0.02, 0.12)
                    & (feat_df["Bias25"] < 0.15)
                )

                is_setup = is_precursor | is_trend

                feat_df["Diag_Breakout"] = future_gain >= 0.07

                feat_df["Diag_Setup"] = (
                    feat_df["Diag_Breakout"] & is_setup
                )
                
                # ===== 事前条件の内訳（検証専用）=====
                feat_df["Diag_Precursor"] = (
                    feat_df["Diag_Breakout"] & is_precursor
                )

                feat_df["Diag_Trend"] = (
                    feat_df["Diag_Breakout"] & is_trend
                )

                feat_df["Diag_VolPrecursor"] = (
                    feat_df["Diag_Breakout"]
                    & (feat_df["VolRatio"] < 1.3)
                )

                feat_df["Diag_RetPrecursor"] = (
                    feat_df["Diag_Breakout"]
                    & feat_df["ret5"].between(-0.06, 0.03)
                )

                feat_df["Diag_VolTrend"] = (
                    feat_df["Diag_Breakout"]
                    & feat_df["VolRatio"].between(1.2, 2.5)
                )

                feat_df["Diag_RetTrend"] = (
                    feat_df["Diag_Breakout"]
                    & feat_df["ret5"].between(0.02, 0.12)
                )

                feat_df["Diag_BiasTrend"] = (
                    feat_df["Diag_Breakout"]
                    & (feat_df["Bias25"] < 0.15)
                )

                feat_df["Diag_Hold"] = (
                    feat_df["Diag_Setup"]
                    & (feat_df["FutureReturn5"] >= 0.04)
                )

                feat_df["Diag_Clean"] = (
                    feat_df["Diag_Hold"]
                    & (
                        future_drawdown
                        > -(feat_df["atr_ratio"] * 2.0).fillna(0.03)
                    )
                )

                cols += [
                    "Diag_Breakout",
                    "Diag_Setup",
                    "Diag_Hold",
                    "Diag_Clean",
                    "Diag_Precursor",
                    "Diag_Trend",
                    "Diag_VolPrecursor",
                    "Diag_RetPrecursor",
                    "Diag_VolTrend",
                    "Diag_RetTrend",
                    "Diag_BiasTrend",
                ]
            return feat_df.iloc[:-5][cols]

        need_training = False
        if not os.path.exists(Config.MODEL_PATH):
            need_training = True
        elif (datetime.now() - datetime.fromtimestamp(os.path.getmtime(Config.MODEL_PATH))).days >= Config.RETRAIN_DAYS:
            need_training = True
        else:
            try:
                self.model = joblib.load(Config.MODEL_PATH)
                # 学習時の特徴量構成を確認し、変更があれば再学習を強制
                base_est = self.model.calibrated_classifiers_[0].estimator
                if hasattr(base_est, "feature_names_in_"):
                    trained_features = list(base_est.feature_names_in_)
                    if trained_features != self.factory.FEATURE_COLS:
                        logger.warning(f"特徴量構成の変更を検知しました（旧:{len(trained_features)}種 -> 新:{len(self.factory.FEATURE_COLS)}種）。再学習を強制します。")
                        need_training = True
            except Exception as e:
                logger.warning(f"モデルチェック中にエラーが発生しました: {e}。再学習を実行します。")
                need_training = True

        # 検証専用モードでは、保存済みモデルの更新周期に関係なく検証を実行
        validate_only = os.environ.get("US_SCREENER_VALIDATE_ONLY") == "1"

        if validate_only:
            need_training = True
            logger.info("検証専用モード：別期間の精度検証を実行します")

        if need_training:
            logger.info("米国株モデル再学習中...")
            # 学習データの準備（データ量が増えるため、メモリ管理に注意）
            results = Parallel(n_jobs=2)(delayed(train_worker)(s, d) for s, d in all_data.items())
            training_dfs = [r for r in results if r is not None]
            if not training_dfs: 
                logger.error("学習に使用できる有効なデータが不足しています。")
                return False

            full_train = pd.concat(training_dfs).sort_index().dropna(subset=["Target"])
            logger.info(f"学習データ件数: {len(full_train)} (上昇事例: {full_train['Target'].sum()})")
            X, y = full_train[self.factory.FEATURE_COLS], full_train["Target"]

            # ===== AI予測精度の検証（時系列・未学習20%）=====
            from sklearn.metrics import roc_auc_score, brier_score_loss

            dates = full_train.index.unique().sort_values()

            if validate_only:
                # 検証専用：評価期間を固定
                eval_start = pd.Timestamp("2026-08-05")
                eval_end = pd.Timestamp("2026-10-19")

                split_pos = dates.searchsorted(eval_start)
                test_end_pos = dates.searchsorted(eval_end, side="right")

            else:
                # 通常運用：従来の処理を維持
                split_pos = int(len(dates) * 0.6)
                test_end_pos = int(len(dates) * 0.8)

            train_dates = dates[:max(0, split_pos - 5)]
            test_dates = dates[split_pos:test_end_pos]

            # ===== 固定評価期間・学習目標の条件別診断 =====
            if validate_only:
                diag_cols = [
                    "Diag_Breakout",
                    "Diag_Setup",
                    "Diag_Hold",
                    "Diag_Clean",
                ]

                diag = full_train.loc[
                    full_train.index.isin(test_dates),
                    diag_cols + ["Target"]
                ]
                
                logger.info(
                    f"診断対象のDiag_Setup合計: "
                    f"{int(diag['Diag_Setup'].sum())}件"
                )
                logger.info(
                    f"診断対象のDiag_Precursor合計: "
                    f"{int(diag['Diag_Precursor'].sum())}件"
                )
                logger.info(
                    f"診断対象のDiag_Trend合計: "
                    f"{int(diag['Diag_Trend'].sum())}件"
                )
                logger.info(
                    f"診断対象のTarget合計: "
                    f"{int(diag['Target'].sum())}件"
                )

                logger.info("=== 学習目標の条件別診断 ===")
                logger.info(f"評価対象: {len(diag)}件")

                for col, label in [
                    ("Diag_Breakout", "5営業日以内に+7%到達"),
                    ("Diag_Setup", "さらに事前条件を通過"),
                    ("Diag_Hold", "さらに5営業日後の終値+4%"),
                    ("Diag_Clean", "さらに途中の下落制限を通過"),
                ]:
                    logger.info(
                        f"{label}: {int(diag[col].sum())}件"
                    )

                logger.info(
                    f"最終Target=1: {int(diag['Target'].sum())}件"
                )

                # ===== 事前条件の内訳診断 =====
                setup_diag_cols = [
                    "Diag_Precursor",
                    "Diag_Trend",
                    "Diag_VolPrecursor",
                    "Diag_RetPrecursor",
                    "Diag_VolTrend",
                    "Diag_RetTrend",
                    "Diag_BiasTrend",
                ]

                setup_diag = full_train.loc[
                    full_train.index.isin(test_dates),
                    setup_diag_cols
                ]

                logger.info("=== 事前条件の内訳診断 ===")

                for col, label in [
                    ("Diag_Precursor", "初動条件を通過"),
                    ("Diag_Trend", "トレンド条件を通過"),
                    ("Diag_VolPrecursor", "初動：出来高条件のみ通過"),
                    ("Diag_RetPrecursor", "初動：ret5条件のみ通過"),
                    ("Diag_VolTrend", "トレンド：出来高条件のみ通過"),
                    ("Diag_RetTrend", "トレンド：ret5条件のみ通過"),
                    ("Diag_BiasTrend", "トレンド：Bias25条件のみ通過"),
                ]:
                    logger.info(
                        f"{label}: {int(setup_diag[col].sum())}件"
                    )

            logger.info(f"検証用の日付範囲: 全{len(dates)}日 / 学習終了位置={split_pos} / 評価終了位置={test_end_pos}")
            logger.info(f"評価対象期間: {test_dates.min()} ～ {test_dates.max()}")


            train_mask = full_train.index.isin(train_dates)
            test_mask = full_train.index.isin(test_dates)

            X_train, y_train = X.loc[train_mask], y.loc[train_mask]
            X_test, y_test = X.loc[test_mask], y.loc[test_mask]

            logger.info("=== AIモデル精度検証 ===")
            logger.info(f"検証用学習件数: {len(X_train)}")
            logger.info(f"未学習評価件数: {len(X_test)}")

            if (
                len(X_train) > 100
                and len(X_test) > 0
                and y_train.nunique() == 2
                and y_test.nunique() == 2
            ):
                eval_base = RandomForestClassifier(
                    n_estimators=400,
                    max_depth=14,
                    n_jobs=-1,
                    random_state=42,
                    class_weight="balanced"
                )

                eval_model = CalibratedClassifierCV(
                    estimator=eval_base,
                    method="sigmoid",
                    cv=TimeSeriesSplit(n_splits=3)
                )

                eval_model.fit(X_train, y_train)

                eval_prob = eval_model.predict_proba(X_test)[:, 1]

                auc = roc_auc_score(y_test, eval_prob)
                brier = brier_score_loss(y_test, eval_prob)

                eval_result = pd.DataFrame({
                    "prob": eval_prob,
                    "Target": y_test.to_numpy(),
                    "VolVCP": X_test["VolVCP"].to_numpy(),
                    "Bias25": X_test["Bias25"].to_numpy(),
                    "RSI": X_test["RSI"].to_numpy(),
                    "ret1": X_test["ret1"].to_numpy(),
                    "MACD_Hist": X_test["MACD_Hist"].to_numpy()
                })

                top_count = max(1, int(len(eval_result) * 0.05))
                top_result = eval_result.nlargest(top_count, "prob")

                # ===== AIの急騰銘柄見逃し診断（検証専用）=====
                if validate_only:
                    logger.info("=== AI急騰銘柄見逃し診断 ===")

                    actual_rise = eval_result[
                        eval_result["Target"] == 1
                    ].copy()

                    logger.info(
                        f"評価対象: {len(eval_result)}件 / "
                        f"実際の目標達成: {len(actual_rise)}件"
                    )

                    if not actual_rise.empty:
                        logger.info(
                            f"目標達成銘柄の平均AI確率: "
                            f"{actual_rise['prob'].mean():.2%}"
                        )
                        logger.info(
                            f"目標達成銘柄の中央値AI確率: "
                            f"{actual_rise['prob'].median():.2%}"
                        )
                        logger.info(
                            f"目標達成銘柄の最大AI確率: "
                            f"{actual_rise['prob'].max():.2%}"
                        )

                        logger.info(
                            "=== 実際の目標達成銘柄・AI確率分布 ==="
                        )

                        probability_ranges = [
                            ("10%未満", actual_rise["prob"] < 0.10),
                            (
                                "10%以上～20%未満",
                                (actual_rise["prob"] >= 0.10)
                                & (actual_rise["prob"] < 0.20)
                            ),
                            (
                                "20%以上～25%未満",
                                (actual_rise["prob"] >= 0.20)
                                & (actual_rise["prob"] < 0.25)
                            ),
                            (
                                "25%以上～30%未満",
                                (actual_rise["prob"] >= 0.25)
                                & (actual_rise["prob"] < 0.30)
                            ),
                            (
                                "30%以上～35%未満",
                                (actual_rise["prob"] >= 0.30)
                                & (actual_rise["prob"] < 0.35)
                            ),
                            (
                                "35%以上～45%未満",
                                (actual_rise["prob"] >= 0.35)
                                & (actual_rise["prob"] < 0.45)
                            ),
                            ("45%以上", actual_rise["prob"] >= 0.45)
                        ]

                        for label, mask in probability_ranges:
                            count = int(mask.sum())

                            logger.info(
                                f"{label}: {count}件 / "
                                f"目標達成銘柄内の割合 "
                                f"{count / len(actual_rise):.2%}"
                            )

                        top_success = int(
                            (top_result["Target"] == 1).sum()
                        )

                        logger.info("=== AIランキング上位5%の捕捉状況 ===")
                        logger.info(
                            f"上位5%の評価件数: {len(top_result)}件"
                        )
                        logger.info(
                            f"上位5%に含まれる目標達成件数: "
                            f"{top_success}件"
                        )
                        logger.info(
                            f"全目標達成件数に対する捕捉率: "
                            f"{top_success / len(actual_rise):.2%}"
                        )
                
                # ===== AI予測確率と実際の達成率の比較（検証専用）=====
                if validate_only:
                    logger.info("=== AI確率校正診断 ===")

                    calibration_ranges = [
                        ("0～5%未満", 0.00, 0.05),
                        ("5～10%未満", 0.05, 0.10),
                        ("10～15%未満", 0.10, 0.15),
                        ("15～20%未満", 0.15, 0.20),
                        ("20～25%未満", 0.20, 0.25),
                        ("25～30%未満", 0.25, 0.30),
                        ("30～35%未満", 0.30, 0.35),
                        ("35～40%未満", 0.35, 0.40),
                        ("40～45%未満", 0.40, 0.45),
                        ("45%以上", 0.45, 1.01),
                    ]

                    for label, lower, upper in calibration_ranges:
                        selected = eval_result[
                            (eval_result["prob"] >= lower)
                            & (eval_result["prob"] < upper)
                        ]

                        if selected.empty:
                            logger.info(f"{label}: 対象なし")
                            continue

                        predicted = selected["prob"].mean()
                        actual = selected["Target"].mean()

                        logger.info(
                            f"{label}: {len(selected)}件 / "
                            f"平均予測確率={predicted:.2%} / "
                            f"実際の達成率={actual:.2%} / "
                            f"差={actual - predicted:+.2%}"
                        )
                
                # ===== テクニカル条件込みの適合率検証 =====
                eval_sell = (
                    ((eval_result["RSI"] > 82) & (eval_result["ret1"] < -0.03))
                    | (eval_result["MACD_Hist"] < 0)
                    | (eval_result["ret1"] < -0.07)
                )

                eval_tech = (
                    (eval_result["VolVCP"] < 1.2)
                    & eval_result["Bias25"].between(-0.15, 0.07)
                )

                logger.info("=== テクニカル条件込みの適合率 ===")

                for threshold in [0.25, 0.30, 0.35, 0.40, 0.45]:
                    selected = eval_result[
                        (eval_result["prob"] >= threshold)
                        & eval_tech
                        & ~eval_sell
                    ]

                    if len(selected) > 0:
                        logger.info(
                            f"確率{threshold:.0%}以上＋厳選条件: "
                            f"{len(selected)}件 / "
                            f"適合率 {selected['Target'].mean():.2%}"
                        )
                    else:
                        logger.info(
                            f"確率{threshold:.0%}以上＋厳選条件: 0件"
                        )

                # ===== MACD除外条件の有効性比較（検証専用）=====
                if validate_only:
                    eval_sell_without_macd = (
                        ((eval_result["RSI"] > 82) & (eval_result["ret1"] < -0.03))
                        | (eval_result["ret1"] < -0.07)
                    )

                    logger.info("=== MACD条件あり・なし比較 ===")

                    for threshold in [0.25, 0.30, 0.35]:
                        base_condition = (
                            (eval_result["prob"] >= threshold)
                            & eval_tech
                        )

                        current_selected = eval_result[
                            base_condition & ~eval_sell
                        ]

                        without_macd = eval_result[
                            base_condition & ~eval_sell_without_macd
                        ]

                        logger.info(
                            f"確率{threshold:.0%}以上 / "
                            f"現行MACD除外あり: {len(current_selected)}件 "
                            f"適合率={current_selected['Target'].mean():.2%}"
                            if len(current_selected) else
                            f"確率{threshold:.0%}以上 / 現行MACD除外あり: 0件"
                        )

                        logger.info(
                            f"確率{threshold:.0%}以上 / "
                            f"MACD除外なし: {len(without_macd)}件 "
                            f"適合率={without_macd['Target'].mean():.2%}"
                            if len(without_macd) else
                            f"確率{threshold:.0%}以上 / MACD除外なし: 0件"
                        )
                # ===== EVプラス・マイナス別の精度比較（検証専用）=====
                if validate_only:
                    ev_check = eval_result.copy()

                    risk_width = (X_test["atr_ratio"].to_numpy() * 2.5).clip(min=0.04)
                    reward_target = (0.07 + ev_check["prob"] * 0.15).clip(lower=0.07)

                    ev_raw = (
                        ev_check["prob"] * reward_target
                        - (1.0 - ev_check["prob"]) * risk_width
                    )

                    ev_check["EV"] = ev_raw * (
                        2.0 - X_test["VolRatio"].to_numpy()
                    ).clip(0.5, 1.5)

                    base_mask = (
                        (ev_check["prob"] >= 0.30)
                        & eval_tech
                        & ~eval_sell
                    )

                    logger.info("=== EV別の適合率比較（30%以上＋現行厳選条件）===")

                    for label, mask in [
                        ("EVプラス", base_mask & (ev_check["EV"] > 0)),
                        ("EVゼロ以下", base_mask & (ev_check["EV"] <= 0))
                    ]:
                        selected = ev_check[mask]

                        if len(selected):
                            logger.info(
                                f"{label}: {len(selected)}件 / "
                                f"適合率 {selected['Target'].mean():.2%}"
                            )
                        else:
                            logger.info(f"{label}: 0件")

                    # ===== EVマイナスの原因診断 =====
                    selected = ev_check[base_mask]

                    logger.info("=== EV計算の内訳診断 ===")

                    if not selected.empty:
                        selected_risk = risk_width[base_mask.to_numpy()]
                        selected_reward = reward_target[base_mask]

                        logger.info(f"診断対象: {len(selected)}件")
                        logger.info(
                            f"平均AI確率: {selected['prob'].mean():.2%}"
                        )
                        logger.info(
                            f"平均想定利益幅: {selected_reward.mean():.2%}"
                        )
                        logger.info(
                            f"平均損切り幅: {selected_risk.mean():.2%}"
                        )
                        logger.info(
                            f"平均EV: {selected['EV'].mean():.4f}"
                        )
                        logger.info(
                            f"最大EV: {selected['EV'].max():.4f}"
                        )

                # ===== AI確率別・5営業日後の騰落率比較 =====
                future_return_test = full_train.loc[
                    test_mask, "FutureReturn5"
                ].to_numpy()

                return_check = eval_result.copy()
                return_check["FutureReturn5"] = future_return_test

                # ===== AI確率30%以上・月別騰落率検証 =====
                monthly_check = return_check.copy()
                monthly_check["Date"] = pd.to_datetime(X_test.index).to_numpy()

                monthly_mask = (
                    (monthly_check["prob"] >= 0.30)
                    & eval_tech
                    & ~eval_sell
                )

                monthly_selected = monthly_check.loc[monthly_mask].copy()
                monthly_selected = monthly_selected.dropna(
                    subset=["FutureReturn5"]
                )

                monthly_selected["Month"] = (
                    monthly_selected["Date"].dt.to_period("M")
                )

                logger.info("=== AI確率30%以上・月別騰落率検証 ===")

                for month, group in monthly_selected.groupby("Month"):
                    returns = group["FutureReturn5"]

                    logger.info(
                        f"{month}: "
                        f"{len(returns)}件 / "
                        f"平均={returns.mean():.2%} / "
                        f"プラス率={(returns > 0).mean():.2%} / "
                        f"-5%以下={(returns <= -0.05).mean():.2%}"
                    )

                if monthly_selected.empty:
                    logger.info("月別検証対象なし")

                # ===== AI確率25%以上・Bias25水準別検証 =====
                bias25_check = return_check.loc[
                    (return_check["prob"] >= 0.25)
                    & eval_tech
                    & ~eval_sell
                ].copy()

                bias25_check = bias25_check.dropna(
                    subset=["FutureReturn5"]
                )

                logger.info("=== AI確率25%以上・Bias25水準別検証 ===")
                logger.info(f"全対象件数: {len(bias25_check)}件")

                bias25_groups = [
                    ("Bias25マイナス", bias25_check["Bias25"] < 0),
                    (
                        "Bias25 0%以上～3%未満",
                        bias25_check["Bias25"].between(
                            0, 0.03, inclusive="left"
                        )
                    ),
                    ("Bias25 3%以上", bias25_check["Bias25"] >= 0.03)
                ]

                for label, mask in bias25_groups:
                    selected = bias25_check.loc[mask]
                    returns = selected["FutureReturn5"]

                    logger.info(f"--- {label} ---")
                    logger.info(f"検証件数: {len(returns)}件")

                    if not returns.empty:
                        logger.info(
                            f"平均騰落率: {returns.mean():.2%}"
                        )
                        logger.info(
                            f"中央値: {returns.median():.2%}"
                        )
                        logger.info(
                            f"プラス率: {(returns > 0).mean():.2%}"
                        )
                        logger.info(
                            f"+4%以上: {(returns >= 0.04).mean():.2%}"
                        )
                        logger.info(
                            f"-5%以下: {(returns <= -0.05).mean():.2%}"
                        )
                    else:
                        logger.info("対象なし")
                # ===== Bias25水準別・5営業日後の騰落率検証 =====
                bias_check = monthly_selected.copy()

                logger.info("=== Bias25水準別・5営業日後の騰落率 ===")

                bias_groups = [
                    ("Bias25マイナス", bias_check["Bias25"] < 0),
                    (
                        "Bias25 0%以上～3%未満",
                        bias_check["Bias25"].between(
                            0, 0.03, inclusive="left"
                        )
                    ),
                    ("Bias25 3%以上", bias_check["Bias25"] >= 0.03)
                ]

                for label, mask in bias_groups:
                    selected = bias_check.loc[mask]
                    returns = selected["FutureReturn5"]

                    logger.info(f"--- {label} ---")
                    logger.info(f"検証件数: {len(returns)}件")

                    if not returns.empty:
                        logger.info(
                            f"平均騰落率: {returns.mean():.2%}"
                        )
                        logger.info(
                            f"中央値: {returns.median():.2%}"
                        )
                        logger.info(
                            f"プラス率: {(returns > 0).mean():.2%}"
                        )
                        logger.info(
                            f"-5%以下: {(returns <= -0.05).mean():.2%}"
                        )
                    else:
                        logger.info("対象なし")
                
                # ===== 大幅下落銘柄の特徴量診断（検証専用）=====
                loss_check = monthly_selected.copy()

                for col in [
                    "VolVCP", "Bias25", "RSI",
                    "MACD_Hist", "ret1"
                ]:
                    loss_check[col] = eval_result.loc[
                        monthly_mask, col
                    ].to_numpy()[
                        return_check.loc[
                            monthly_mask, "FutureReturn5"
                        ].notna().to_numpy()
                    ]

                loss_check["atr_ratio"] = X_test[
                    "atr_ratio"
                ].to_numpy()[
                    monthly_mask.to_numpy()
                ][
                    return_check.loc[
                        monthly_mask, "FutureReturn5"
                    ].notna().to_numpy()
                ]

                loss_check["LargeLoss"] = (
                    loss_check["FutureReturn5"] <= -0.05
                )

                logger.info("=== 大幅下落銘柄の特徴量比較 ===")

                for label, group in [
                    ("-5%以下", loss_check[loss_check["LargeLoss"]]),
                    ("-5%超", loss_check[~loss_check["LargeLoss"]])
                ]:
                    logger.info(f"--- {label}: {len(group)}件 ---")

                    for col in [
                        "VolVCP", "Bias25", "RSI",
                        "MACD_Hist", "ret1", "atr_ratio"
                    ]:
                        logger.info(
                            f"{col}: 平均={group[col].mean():.4f} / "
                            f"中央値={group[col].median():.4f}"
                        )

                logger.info("=== AI確率別・5営業日後の騰落率比較 ===")

                for threshold in [0.25, 0.30, 0.35]:
                    return_mask = (
                        (return_check["prob"] >= threshold)
                        & eval_tech
                        & ~eval_sell
                    )

                    selected_returns = (
                        return_check.loc[
                            return_mask, "FutureReturn5"
                        ].dropna()
                    )

                    logger.info(
                        f"--- AI確率{threshold:.0%}以上 ---"
                    )
                    logger.info(
                        f"検証対象件数: {len(selected_returns)}件"
                    )

                    if not selected_returns.empty:
                        logger.info(
                            f"平均騰落率: {selected_returns.mean():.2%}"
                        )
                        logger.info(
                            f"中央値: {selected_returns.median():.2%}"
                        )
                        logger.info(
                            f"プラス率: {(selected_returns > 0).mean():.2%}"
                        )
                        logger.info(
                            f"+4%以上: {(selected_returns >= 0.04).mean():.2%}"
                        )
                        logger.info(
                            f"-5%以下: {(selected_returns <= -0.05).mean():.2%}"
                        )
                    else:
                        logger.info("検証対象なし")
                        
                # ===== AI確率別の適合率診断 =====
                logger.info("=== AI確率別の適合率 ===")

                for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
                    selected = eval_result[
                        eval_result["prob"] >= threshold
                    ]

                    if len(selected) > 0:
                        logger.info(
                            f"確率{threshold:.0%}以上: "
                            f"{len(selected)}件 / "
                            f"適合率 {selected['Target'].mean():.2%}"
                        )
                    else:
                        logger.info(
                            f"確率{threshold:.0%}以上: 0件"
                        )
                
                high_prob = eval_result[
                    eval_result["prob"] >= Config.THRESHOLD_NORMAL
                ]

                logger.info(f"評価期間の上昇事例率: {y_test.mean():.4f}")
                logger.info(f"ROC-AUC: {auc:.4f}")
                logger.info(f"Brier Score: {brier:.4f}")
                logger.info(
                    f"確率上位5%の適合率: "
                    f"{top_result['Target'].mean():.4f}"
                )
                logger.info(
                    f"45%基準の通過件数: {len(high_prob)}"
                )

                if len(high_prob) > 0:
                    logger.info(
                        f"45%基準の適合率: "
                        f"{high_prob['Target'].mean():.4f}"
                    )
                else:
                    logger.info("45%基準の適合率: 対象なし")

                del eval_model, eval_base
            else:
                logger.warning(
                    "評価データ不足、または正解ラベルが1種類のため検証を省略"
                )

            logger.info("=== AIモデル精度検証終了 ===")

            # ===== 検証専用モードはここで終了 =====
            if validate_only:
                logger.info("検証専用モード終了：本番モデルは更新しません")
                self.model = joblib.load(Config.MODEL_PATH)
                return True
                
            base_model = RandomForestClassifier(n_estimators=400, max_depth=14, n_jobs=-1, random_state=42, class_weight="balanced")
            self.model = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=TimeSeriesSplit(n_splits=3))
            self.model.fit(X, y)

            if os.environ.get("US_SCREENER_VALIDATE_ONLY") != "1":
                joblib.dump(self.model, Config.MODEL_PATH)
        else:
            self.model = joblib.load(Config.MODEL_PATH)

        # ===== 保存済みモデル診断 =====
        if os.path.exists(Config.MODEL_PATH):
            model_time = datetime.fromtimestamp(
                os.path.getmtime(Config.MODEL_PATH)
            )
            logger.info(
                f"モデル最終更新日時: {model_time}"
            )
            logger.info(
                f"モデル再学習実施: {need_training}"
            )

        return self.model is not None

    def _inference(self, feature_dict: Dict, threshold: float) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
        if not feature_dict: return pd.DataFrame(), pd.DataFrame(), 0.0

        symbols = list(feature_dict.keys())
        features = pd.DataFrame([feature_dict[s] for s in symbols])
        proba = self.model.predict_proba(features[self.factory.FEATURE_COLS])

        # クラス数のチェック（学習データにTarget=1が不在の場合のIndexErrorを防止）
        if proba.shape[1] < 2:
            logger.error("AIモデルの学習データに正解（Target=1）が含まれていなかったため、推論をスキップします。")
            return pd.DataFrame(), pd.DataFrame(), 0.0

        probs = proba[:, 1]
        res_df = pd.DataFrame({"symbol": symbols, "prob": probs})
        res_df = pd.concat([res_df, features.reset_index(drop=True)], axis=1)
        
        res_df["RiskWidth"] = (res_df["atr_ratio"] * 2.5).clip(lower=0.04)
        res_df["RewardTarget"] = (0.07 + (res_df["prob"] * 0.15)).clip(lower=0.07)
        res_df["EV_Raw"] = (res_df["prob"] * res_df["RewardTarget"]) - ((1.0 - res_df["prob"]) * res_df["RiskWidth"])
        res_df["EV"] = res_df["EV_Raw"] * (2.0 - res_df["VolRatio"]).clip(0.5, 1.5)
        
        cond_sell = ((res_df["RSI"] > 82) & (res_df["ret1"] < -0.03)) | (res_df["MACD_Hist"] < 0) | (res_df["ret1"] < -0.07)
        cond_tech = (res_df["VolVCP"] < 1.2) & (res_df["Bias25"].between(-0.15, 0.07))
        cond_prob = (res_df["prob"] >= threshold)
        
        res_df["is_sell_signal"] = cond_sell

        # ===== 厳選条件の診断ログ =====
        logger.info("=== AI厳選条件の診断 ===")
        logger.info(f"分析対象: {len(res_df)}銘柄")
        logger.info(f"最大AI確率: {res_df['prob'].max():.3f}")
        logger.info(f"適用閾値: {threshold:.3f}")

        logger.info(f"確率条件クリア: {cond_prob.sum()}件")
        logger.info(f"VolVCP条件クリア: {(res_df['VolVCP'] < 1.2).sum()}件")
        logger.info(f"Bias25条件クリア: {res_df['Bias25'].between(-0.15, 0.07).sum()}件")
        logger.info(f"売り判定該当: {cond_sell.sum()}件")

        logger.info(f"確率＋テクニカル通過: {(cond_prob & cond_tech).sum()}件")
        logger.info(f"最終厳選通過: {(cond_prob & cond_tech & ~cond_sell).sum()}件")

        # ===== 30%基準の比較診断（本番選定には使用しない）=====
        diagnostic_30 = res_df[
            (res_df["prob"] >= 0.30)
            & cond_tech
            & ~cond_sell
        ].sort_values("prob", ascending=False)

        logger.info("=== 30%基準の比較診断（通知対象外）===")
        logger.info(f"30%以上＋厳選条件: {len(diagnostic_30)}件")

        if not diagnostic_30.empty:
            logger.info(
                diagnostic_30[
                    ["symbol", "prob", "VolVCP", "Bias25", "EV"]
                ].head(10).to_string(index=False)
            )
        # ===== 30%以上の候補が除外される理由を診断 =====
        diag_prob = res_df["prob"] >= 0.30

        logger.info("=== 30%以上の候補・除外理由診断 ===")
        logger.info(f"AI確率30%以上: {diag_prob.sum()}件")

        logger.info(
            f"VolVCP条件で除外: "
            f"{(diag_prob & ~(res_df['VolVCP'] < 1.2)).sum()}件"
        )

        logger.info(
            f"Bias25条件で除外: "
            f"{(diag_prob & ~res_df['Bias25'].between(-0.15, 0.07)).sum()}件"
        )

        logger.info(
            f"売り判定で除外: "
            f"{(diag_prob & cond_sell).sum()}件"
        )

        logger.info(
            f"全条件通過: "
            f"{(diag_prob & cond_tech & ~cond_sell).sum()}件"
        )
        # ===== 売り判定3条件の内訳診断 =====
        sell_rsi = (
            (res_df["RSI"] > 82)
            & (res_df["ret1"] < -0.03)
        )
        sell_macd = res_df["MACD_Hist"] < 0
        sell_drop = res_df["ret1"] < -0.07

        logger.info("=== 30%以上候補・売り判定の内訳 ===")
        logger.info(
            f"RSI過熱＋下落: {(diag_prob & sell_rsi).sum()}件"
        )
        logger.info(
            f"MACD_Histマイナス: {(diag_prob & sell_macd).sum()}件"
        )
        logger.info(
            f"前日比-7%未満: {(diag_prob & sell_drop).sum()}件"
        )
        logger.info(
            f"売り判定合計（重複除外）: {(diag_prob & cond_sell).sum()}件"
        )
        logger.info("=== AI確率上位10銘柄 ===")
        logger.info(
            res_df.sort_values("prob", ascending=False)[
                ["symbol", "prob", "VolVCP", "Bias25",
                 "MACD_Hist", "EV", "is_sell_signal"]
            ].head(10).to_string(index=False)
        )

        filtered = res_df[cond_prob & cond_tech & ~cond_sell].sort_values("EV", ascending=False)

        if filtered.empty and not res_df.empty:
            filtered = res_df[cond_tech & ~cond_sell].sort_values("prob", ascending=False).head(3)
            if not filtered.empty: filtered["is_potential"] = True

        return filtered.head(5), res_df, res_df['prob'].max()

    def _notify(self, results: Tuple[pd.DataFrame, pd.DataFrame], symbols_df: pd.DataFrame, is_market_good: bool, max_prob: float):
        buy_results, sell_results = results
        name_map = dict(zip(symbols_df["Ticker"], symbols_df["Name"]))
        
        # 準候補（救済ロジック）かどうかの判定
        is_potential = not buy_results.empty and buy_results.get("is_potential", pd.Series([False]*len(buy_results))).any()

        if is_potential:
            msg = [f"【US株AI準候補・要監視】(最大確率: {max_prob:.1%})"]
            msg.append("（※厳選基準に満たないため、確率は低めです）")
        else:
            msg = [f"【US株AI厳選ランキング】(最大確率: {max_prob:.1%})"]

        if not is_market_good: msg.append("（⚠️US市場 弱気トレンド）")

        if buy_results.empty:
            msg.append("該当なし")
        else:
            for i, (_, row) in enumerate(buy_results.iterrows(), 1):
                name = name_map.get(row['symbol'], "Unknown")
                stop_loss = row['Close'] * (1 - row['atr_ratio'] * 2.2)
                rank_label = "準" if is_potential else f"{i}位"
                msg.append(f"{rank_label} {row['symbol']} {name[:10]}\n  価格:${row['Close']:.2f} (損切:${stop_loss:.2f})\n  確率:{row['prob']:.1%} 期待値:{row['EV']:.2f}")

        # 履歴管理 (JSTで記録)
        jst = timezone(timedelta(hours=9))
        today_jst = datetime.now(jst).date()
        history_cols = ["date", "symbol", "highest_price", "entry_price",
                        "status", "exit_date", "exit_reason", "exit_price",
                        "last_recommended_date"]
        history_df = pd.DataFrame(columns=history_cols)
        if os.path.exists(Config.HISTORY_PATH):
            history_df = pd.read_csv(Config.HISTORY_PATH)
            history_df["date"] = pd.to_datetime(history_df["date"]).dt.date
            # 後方互換: 旧形式（4列）の既存行は監視中として読み替える
            for col in history_cols:
                if col not in history_df.columns:
                    history_df[col] = None
            history_df["status"] = history_df["status"].fillna("監視中")
            history_df = history_df[history_cols]

        # 売りシグナル・トレールストップ
        if not history_df.empty:
            active = history_df[(history_df["date"] < today_jst) & (history_df["status"] == "監視中")]
            monitored = active.merge(sell_results, on='symbol', how='inner') if not sell_results.empty else active.iloc[0:0].copy()
            # 母集団外監視: 当日の推論母集団にいない監視中銘柄も価格を取得して判定する。
            # テクニカル指標が取れないため価格ベース判定のみ（急落・トレーリング・タイムストップ）。
            # 取得失敗時は監視不能として監視中のまま残し、終了扱いにしない。
            covered = set(monitored['symbol']) if not monitored.empty else set()
            missing_symbols = sorted(set(active['symbol']) - covered)
            if missing_symbols:
                extra_rows = []
                try:
                    raw = yf.download(missing_symbols, period="5d", auto_adjust=True,
                                      group_by="ticker", progress=False, timeout=15)
                except Exception:
                    raw = None
                for sym in missing_symbols:
                    try:
                        sdf = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
                        sdf = sdf.dropna(subset=["Close"])
                        if len(sdf) < 1:
                            continue
                        close = float(sdf["Close"].iloc[-1])
                        high = float(sdf["High"].iloc[-1]) if "High" in sdf.columns else close
                        ret1 = float(sdf["Close"].iloc[-1] / sdf["Close"].iloc[-2] - 1) if len(sdf) >= 2 else 0.0
                    except Exception:
                        continue
                    extra_rows.append({"symbol": sym, "Close": close, "High": high,
                                       "ret1": ret1, "atr_ratio": np.nan,
                                       "is_sell_signal": ret1 < -0.07,
                                       "price_only": True})
                if extra_rows:
                    extra = active[active['symbol'].isin([r["symbol"] for r in extra_rows])].merge(
                        pd.DataFrame(extra_rows), on='symbol', how='inner')
                    monitored = pd.concat([monitored, extra], ignore_index=True)
                unmonitored = len(missing_symbols) - len(extra_rows)
                if unmonitored:
                    logger.info(f"母集団外監視不能: {unmonitored}件（監視中のまま継続）")
            if not monitored.empty:
                # highest_priceを当日価格でmax更新してから判定する（冪等: maxのため再実行で変わらない）
                price_col = 'High' if 'High' in monitored.columns else 'Close'
                monitored['highest_price'] = monitored[['highest_price', price_col]].max(axis=1)
                for _, m_row in monitored.iterrows():
                    mask = ((history_df['symbol'] == m_row['symbol'])
                            & (history_df['status'] == "監視中")
                            & (history_df['date'] < today_jst))
                    history_df.loc[mask, 'highest_price'] = history_df.loc[mask, 'highest_price'].clip(lower=m_row[price_col])
                # タイムストップ（保有期間経過）判定
                monitored['holding_days'] = (today_jst - monitored['date']).apply(lambda x: x.days)
                monitored['is_time_stop'] = monitored['holding_days'] >= Config.MAX_HOLDING_DAYS
                
                # トレールストップ判定
                monitored['dynamic_stop_ratio'] = (monitored['atr_ratio'] * Config.TRAILING_STOP_ATR_MULT).clip(0.05, 0.15).fillna(0.05)
                monitored['is_trailing'] = monitored['Close'] < monitored['highest_price'] * (1 - monitored['dynamic_stop_ratio'])
                
                to_sell = monitored[monitored['is_sell_signal'] | monitored['is_trailing'] | monitored['is_time_stop']]
                if not to_sell.empty:
                    msg.append("\n【⚠️ 米国株 売り・手仕舞い警戒】")
                    for _, s_row in to_sell.iterrows():
                        # 売却理由の特定
                        reason = "テクニカル売り"
                        if s_row['is_time_stop']: reason = f"タイムストップ({Config.MAX_HOLDING_DAYS}日経過)"
                        elif s_row['is_trailing']: reason = f"トレール下落(-{s_row['dynamic_stop_ratio']:.1%})"
                        elif s_row['ret1'] < -0.07: reason = f"急落({s_row['ret1']:.1%})"
                        
                        if s_row.get('price_only', False) is True: reason = reason + "（母集団外・価格判定）"
                        msg.append(f"・{s_row['symbol']} 価格:${s_row['Close']:.2f} ({reason})")
                        # 履歴は削除せず、終了として記録する（冪等性: 終了行は再監視されない）
                        mask = ((history_df['symbol'] == s_row['symbol'])
                                & (history_df['status'] == "監視中")
                                & (history_df['date'] < today_jst))
                        history_df.loc[mask, "status"] = "終了"
                        history_df.loc[mask, "exit_date"] = today_jst
                        history_df.loc[mask, "exit_reason"] = reason
                        history_df.loc[mask, "exit_price"] = s_row['Close']

        if not buy_results.empty:
            # 重複整理: 監視中の同一銘柄は新規行を作らず再推奨日だけ更新する。
            # 終了後に再推奨された場合のみ新規行を作る（冪等: 同日再実行でも行は増えない）。
            active_symbols = set(history_df.loc[history_df["status"] == "監視中", "symbol"]) if not history_df.empty else set()
            new_rows = []
            for _, b_row in buy_results.drop_duplicates(subset=["symbol"]).iterrows():
                if b_row["symbol"] in active_symbols:
                    mask = ((history_df["symbol"] == b_row["symbol"])
                            & (history_df["status"] == "監視中"))
                    history_df.loc[mask, "last_recommended_date"] = today_jst
                else:
                    new_rows.append({"date": today_jst, "symbol": b_row["symbol"],
                                     "highest_price": b_row["Close"], "entry_price": b_row["Close"],
                                     "status": "監視中", "exit_date": None,
                                     "exit_reason": None, "exit_price": None,
                                     "last_recommended_date": today_jst})
                    active_symbols.add(b_row["symbol"])
            if new_rows:
                history_df = pd.concat([history_df, pd.DataFrame(new_rows)], ignore_index=True)
        
        history_df.to_csv(Config.HISTORY_PATH, index=False)
        
        full_msg = "\n".join(msg)
        logger.info(full_msg)
        if Config.LINE_ACCESS_TOKEN:
            requests.post("https://api.line.me/v2/bot/message/push", 
                          headers={"Authorization": f"Bearer {Config.LINE_ACCESS_TOKEN}"},
                          json={"to": Config.LINE_USER_ID, "messages": [{"type": "text", "text": full_msg}]})

if __name__ == "__main__":
    try:
        USStockScreener().run()
    except Exception as e:
        logger.exception("US Screener Error")
