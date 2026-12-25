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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss

# =========================================================
# ロギングと警告の設定
# =========================================================
class JSTFormatter(logging.Formatter):
    """ログのタイムスタンプをJSTで出力するためのカスタムフォーマッター"""
    converter = lambda *args: datetime.now(timezone(timedelta(hours=9))).timetuple()

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc) + timedelta(hours=9)
        if datefmt:
            return dt.strftime(datefmt)
        else:
            return dt.isoformat(sep=" ", timespec="milliseconds")

warnings.filterwarnings("ignore")

handler = logging.StreamHandler()
handler.setFormatter(JSTFormatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S,%f'))
logging.basicConfig(level=logging.INFO, handlers=[handler])
logger = logging.getLogger(__name__)

# yfinanceの内部ログ出力を抑制してエラーログの煩雑さを抑える
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
logging.getLogger('urllib3').setLevel(logging.CRITICAL)

# yfinanceのキャッシュ警告対策（GitHub Actions環境などでの権限エラー回避）
yf.set_tz_cache_location(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))

# =========================================================
# Configuration
# =========================================================
class Config:
    """
    システム全体の設定（定数）を管理するクラスです。
    パス、APIトークン、対象市場、モデルの再学習頻度などをここで一元管理します。
    """
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_PATH = os.path.join(BASE_DIR, "market.db")
    MODEL_PATH = os.path.join(BASE_DIR, "model_v2.pkl")
    RETURN_MODEL_PATH = os.path.join(BASE_DIR, "return_model_v1.pkl")
    HISTORY_PATH = os.path.join(BASE_DIR, "recommendation_history.csv")
    LINE_ACCESS_TOKEN = os.getenv("LINE_BOT_TOKEN")
    LINE_USER_ID = os.getenv("LINE_USER_ID") or "dummy"
    TARGET_MARKETS = ["プライム", "スタンダード", "グロース"]
    RETRAIN_DAYS = 7
    THRESHOLD_STRICT = 0.40  # 地合いが悪い時
    THRESHOLD_NORMAL = 0.35  # 標準（ログの0.357に合わせて緩和）
    TRAILING_STOP_ATR_MULT = 2.5  # ATRの何倍下落したらトレールストップを発動するか（推奨: 2.0-3.0）
    
    PORTFOLIO_SIZE = 30000    # 運用予算（S株/少額運用 3万円）
    RISK_PER_TRADE = 0.05     # 1トレードの許容損失（資金の5%：3万円なら1500円まで）
    MAX_HOLDING_DAYS = 10     # タイムストップ（10日間動かなければ撤退）

    # ===== Target Label =====
    PRECURSOR_VOL_MIN = 0.7
    PRECURSOR_VOL_MAX = 1.6

    PRECURSOR_RET5_MIN = -0.03
    PRECURSOR_RET5_MAX = 0.05

    PRECURSOR_VOLVCP_MAX = 0.95

    PRECURSOR_RSI_MIN = 40
    PRECURSOR_RSI_MAX = 70

    PRECURSOR_STAGE2_SCORE_MIN = 1

    PRECURSOR_SLOPE20_MIN = -0.003
    PRECURSOR_SLOPECROSS_MIN = -0.003

    PRECURSOR_BIAS25_MIN = -0.06
    PRECURSOR_BIAS25_MAX = 0.05

    TREND_VOL_MIN = 0.9
    TREND_VOL_MAX = 2.0
    TREND_RET5_MIN = 0.005
    TREND_RET5_MAX = 0.04
    TREND_RSI_MAX = 75
    TREND_SLOPE10_MIN = -0.002

    BREAKOUT_GAIN_MIN = 0.03
    BREAKOUT_CLOSE_GAIN_MIN = 0.01
    BREAKOUT_GAIN_MAX = 0.15

    SUSTAIN_10D_GAIN_MIN = 0.01
    SUSTAIN_CLOSE_GAIN_MIN = 0.02

    CLEAN_MOVE_ATR_MULT = 2.0
    CLEAN_MOVE_DRAWDOWN_MIN = 0.03
    CLEAN_MOVE_DRAWDOWN_MAX = 0.10
    
    # 財務・マクロ・イベント用設定
    MACRO_TICKERS_JP = {"VXJ": "^JNIV", "JPY": "JPY=X"} # 日経平均ボラティリティ・インデックス, USD/JPY
    FUNDAMENTAL_COLS = ["days_to_earnings"] # 現時点では決算日までの日数のみ

    # ===== Feature Engineering =====

    # 移動平均
    MA_PERIODS = [5, 25, 75, 200]
    
    # ボリンジャーバンド
    BB_PERIOD = 25
    BB_STD1 = 1
    BB_STD2 = 2
    
    # 出来高
    VOLRATIO_PERIOD = 25
    
    # リターン
    RETURN_PERIODS = [1, 3, 5, 10, 20]

    # 直近高値までの距離
    HIGH20_PERIOD = 20
    
    # VCP
    VCP_SHORT = 10
    VCP_LONG = 60
    
    # Relative Strength
    RS_PERIOD = 63
    RS20_PERIOD = 20
    
    # RSI
    RSI_PERIOD = 14
    
    # MACD
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    
    # Slope
    SLOPE_SHORT = 10
    SLOPE_LONG = 20
    
    # ATR
    ATR_PERIOD = 14
    
    # ローソク足
    BIG_CANDLE_THRESHOLD = 0.03
    
    # デフォルト値
    DEFAULT_DAYS_TO_EARNINGS = 30
    DEFAULT_MACRO_VXJ = 20
    DEFAULT_MACRO_JPY = 150
    

    # ===== Inference / Ranking =====

    DYNAMIC_THRESHOLD_TRIGGER = 0.30      # 最大確率がこれ以下なら動的閾値を使わない
    DYNAMIC_THRESHOLD_RATIO = 0.95         # 最大確率×この倍率

    TECH_VOLRATIO_MIN = 0.25              # 最低出来高倍率
    TECH_VOLVCP_MAX = 1.80
    TECH_BIAS25_MIN = -0.25
    TECH_BIAS25_MAX = 0.15

    SLOPE20_MIN = -0.01                   # 通常のSlope条件
    SLOPE20_RELAXED = -0.015              # 高確率時の緩和条件
    HIGH_PROB_RELAX = 0.35                # Slope緩和開始確率

    EV_MIN = 0.00                         # ランキング対象最低EV

    SIGNAL_HONMEI_PROB = 0.42
    SIGNAL_HONMEI_EV = 0.04

    SIGNAL_YURYOKU_PROB = 0.40
    SIGNAL_YURYOKU_EV = 0.02

    BREAKOUT_VOL_MAX = 1.20
    BREAKOUT_RET5_MAX = 0.02

    POTENTIAL_VOL_MIN = 0.10
    POTENTIAL_TOP_N = 5

    BUY_TOP_N = 5
    DEBUG_TOP_N = 10

    STOPLOSS_ATR_MULT = 2.0

    # ===== EVスコアリング =====

    # ----- Risk -----
    RISK_ATR_MULT = 1.5
    RISK_WIDTH_MIN = 0.03

    # ----- Reward -----
    REWARD_BASE = 0.07
    REWARD_PROB_WEIGHT = 0.12

    # Biasボーナス
    REWARD_BIAS_MIN = -0.20
    REWARD_BIAS_MAX = 0.00
    REWARD_BIAS_WEIGHT = 0.30

    # Slopeボーナス
    SLOPE_SCORE_MIN = -0.5
    SLOPE_SCORE_MAX = 1.0
    REWARD_SLOPE_WEIGHT = 0.05

    # Stage2ボーナス
    REWARD_STAGE2_WEIGHT = 0.015

    # RS20ボーナス
    RS20_BASE = 1.0
    RS20_MIN = -0.10
    RS20_MAX = 0.20
    REWARD_RS20_WEIGHT = 0.05

    # Reward上下限
    REWARD_MIN = 0.07
    REWARD_MAX = 0.25

    # ----- EV補正 -----

    VOL_EXPANSION_CENTER = 1.2
    VOL_EXPANSION_PEAK = 1.5
    VOL_EXPANSION_MIN = 0.9

    ACCEL_BONUS_POSITIVE = 1.10
    ACCEL_BONUS_NEGATIVE = 0.70
    ACCEL_BONUS_NORMAL = 1.00

    SUSTAINABILITY_STAGE2_WEIGHT = 0.10

    # ===== ログ設定 =====
    DEBUG_DELETE_LOG = False      # DuckDB削除ログ
    DEBUG_BATCH_LOG = False       # バッチ処理ログ
    DEBUG_FEATURE_LOG = True     # 特徴量生成ログ
    DEBUG_AI_LOG = False          # AI推論詳細ログ
    DEBUG_TARGET_LOG = False      # Target作成ログ

    # ===== AIデバッグ =====
    DEBUG_TOP_FEATURES = True      # 上位銘柄の特徴量表示

    DEBUG_SHOW_ALL_FEATURES = False
    
    DEBUG_FEATURE_COLUMNS = [
        "symbol",
        "signal_type",
        "prob",
        "EV",
        "Close",
        "atr_ratio",
        "Stage2_Score",
        "VolRatio",
        "RelativeStrength",
        "Slope20",
        "Slope10",
        "SlopeCross",
        "Bias200",
        "Bias75",
        "Bias25",
        "RSI",
        "MACD_Hist",
        "ret5",
        "Momentum_Change",
        "VolVCP",
    ]

    # ===== AI特徴量設定 =====

    # テクニカル指標
    USE_TECHNICAL_FEATURES = True
    
    # 出来高・需給系
    USE_VOLUME_FEATURES = True
    
    # 相場環境・マクロ系
    USE_MACRO_FEATURES = False
    
    # 決算イベント系
    USE_EVENT_FEATURES = False


    SETUP_SLOPE20_MIN = -0.001
    SETUP_SMA75_RATIO = 1.01

    # ===== Sell Signal =====

    SELL_RSI_HIGH = 80
    SELL_RET1_RSI = -0.02
    
    SELL_MACD_SLOPE20 = -0.01
    SELL_MACD_BB_MULT = 0.2
    
    SELL_SMA25_BREAK = 0.97
    SELL_RET1_SMA = -0.01
    
    SELL_RET1_DROP = -0.05
    
    SELL_SCORE_THRESHOLD = 2

    SELL_SLOPE10_MAX = 0.05


# =========================================================
# Feature Engineering (Unified)
# =========================================================
class FeatureFactory:

    TECHNICAL_FEATURES = [
        "SMA5", "SMA25", "SMA75", "SMA200",
        "Bias5", "Bias25", "Bias75", "Bias200",
        "BB_UP1", "BB_LOW1", "BB_UP2", "BB_LOW2",
        "Slope10", "Slope20", "SlopeAccel", "SlopeCross",
        "ret10", "RSI", "MACD_Hist", "Momentum_Change",
        "ret1", "ret3", "ret5", "ret20",
        "atr_ratio",
        "Stage2_Score",
        "RelativeStrength",
        "RS20",
        "High20_Distance",
        "BBWidth"
    ]
    
    
    VOLUME_FEATURES = [
        "VolRatio",
        "VolVCP",
        "Bull",
        "BigBull",
        "BigBear",
        "UpVolumeShare"
    ]
    
    
    EVENT_FEATURES = [
        "GapRate",
        "Days_To_Earnings"
    ]
    
    
    MACRO_FEATURES = [
        "Macro_VXJ",
        "Macro_JPY"
    ]
    
    
    FEATURE_COLS = []
    
    if Config.USE_TECHNICAL_FEATURES:
        FEATURE_COLS += TECHNICAL_FEATURES
    
    if Config.USE_VOLUME_FEATURES:
        FEATURE_COLS += VOLUME_FEATURES
    
    if Config.USE_EVENT_FEATURES:
        FEATURE_COLS += EVENT_FEATURES
    
    if Config.USE_MACRO_FEATURES:
        FEATURE_COLS += MACRO_FEATURES

    @staticmethod
    def add_moving_average(df: pd.DataFrame) -> pd.DataFrame:
        close = df["Close"]

        for n in Config.MA_PERIODS:
            df[f"SMA{n}"] = close.rolling(n).mean()
            df[f"Bias{n}"] = (
                close - df[f"SMA{n}"]
            ) / df[f"SMA{n}"].replace(0, np.nan)

        return df

    @staticmethod
    def add_stage2_score(df: pd.DataFrame) -> pd.DataFrame:
    
        close = df["Close"]
    
        df["is_long_uptrend"] = (
            (close > df["SMA200"])
            & (df["SMA200"] > df["SMA200"].shift(1))
        )
    
        df["is_alignment"] = (
            (df["SMA25"] > df["SMA75"])
            & (df["SMA75"] > df["SMA200"])
        )
    
        df["Stage2_Score"] = (
            df["is_long_uptrend"].astype(int)
            + df["is_alignment"].astype(int)
        )
    
        return df

    @staticmethod
    def calculate_metrics(df: pd.DataFrame, fundamentals: Dict = None, macro_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        移動平均、ボリンジャーバンド、出来高比率、スロープ（傾き）などの
        テクニカル指標を計算します。
        """
        df = df.copy()
        close = df["Close"]
        
        df = FeatureFactory.add_moving_average(df)

        df = FeatureFactory.add_stage2_score(df)

        # ボリンジャーバンド
        # screening_ai.py の計算式に合わせる
        df["BB_MID"] = df["SMA25"]
        df["BB_STD"] = close.rolling(Config.BB_PERIOD).std()
        std25 = df["BB_STD"]

        df["BB_UP1"] = df["SMA25"] + Config.BB_STD1 * std25
        df["BB_LOW1"] = df["SMA25"] - Config.BB_STD1 * std25
        
        df["BB_UP2"] = df["SMA25"] + Config.BB_STD2 * std25
        df["BB_LOW2"] = df["SMA25"] - Config.BB_STD2 * std25

        # ボリンジャーバンド幅
        # 値動きが収縮しているかを表す
        df["BBWidth"] = (
            (df["BB_UP2"] - df["BB_LOW2"])
            / df["SMA25"].replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan)

        # 出来高とリターン
        df["VolRatio"] = (
            df["Volume"] /
            df["Volume"].rolling(Config.VOLRATIO_PERIOD).mean().replace(0, np.nan)
        )
        for n in Config.RETURN_PERIODS:
            df[f"ret{n}"] = close.pct_change(n)

        # 直近20日高値までの距離
        # 前日までの20日間高値を基準にすることで、
        # 「現在値がブレイクラインにどれだけ近いか」を表す
        prior_high20 = (
            df["High"]
            .shift(1)
            .rolling(Config.HIGH20_PERIOD)
            .max()
        )

        df["High20_Distance"] = (
            close / prior_high20 - 1
        ).replace([np.inf, -np.inf], np.nan)

        # 上昇日に集中した出来高の割合
        # 直近25日間の総出来高に対して、
        # 陽線日の出来高がどれだけ占めるかを表す
        up_volume = df["Volume"].where(close > df["Open"], 0)

        df["UpVolumeShare"] = (
            up_volume.rolling(Config.VOLRATIO_PERIOD).sum()
            / df["Volume"].rolling(Config.VOLRATIO_PERIOD).sum().replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan)

        # ボラティリティの収束 (VCP: Volatility Contraction Pattern)
        # 短期のボラティリティが長期に対して低下しているか（＝エネルギーが溜まっているか）
        vol_short = close.pct_change().rolling(Config.VCP_SHORT).std()
        vol_long = close.pct_change().rolling(Config.VCP_LONG).std()
        df["VolVCP"] = vol_short / (vol_long + 1e-9)
        # Relative Strength（過去約3か月の強さ）
        # 値が大きいほど最近の株価が強い
        df["RelativeStrength"] = (
            close / close.rolling(Config.RS_PERIOD).mean()
        ).replace([np.inf, -np.inf], np.nan)

        df["RS20"] = (
            close / close.shift(Config.RS20_PERIOD)
        ).replace([np.inf, -np.inf], np.nan)

        df["GapRate"] = (
            df["Open"] / df["Close"].shift(1) - 1
        ).replace([np.inf, -np.inf], np.nan)

        # RSI (14日間)
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=Config.RSI_PERIOD).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=Config.RSI_PERIOD).mean()
        rs = gain / (loss + 1e-9)
        df["RSI"] = 100 - (100 / (1 + rs))

        # MACD (12, 26, 9)
        ema12 = close.ewm(span=Config.MACD_FAST, adjust=False).mean()
        ema26 = close.ewm(span=Config.MACD_SLOW, adjust=False).mean()
        df["MACD_Hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=Config.MACD_SIGNAL, adjust=False).mean()

        # スロープ (線形回帰によるトレンド検知)
        def calc_slope(series):
            if len(series) < 10: return 0
            y = series.values
            x = np.arange(len(y))
            slope = np.polyfit(x, y, 1)[0]
            return slope / (y[-1] + 1e-9) # 価格で割って正規化（％表記）

        df["Slope10"] = close.rolling(Config.SLOPE_SHORT).apply(calc_slope, raw=False)
        df["Slope20"] = close.rolling(Config.SLOPE_LONG).apply(calc_slope, raw=False)
        df["SlopeAccel"] = df["Slope10"].diff()

        # ★追加（初動検知用）
        df["SlopeCross"] = df["Slope10"] - df["Slope20"]

        # ATR比率
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - close.shift()).abs(),
            (df["Low"] - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(Config.ATR_PERIOD).mean()
        df["atr_ratio"] = atr / close.replace(0, np.nan)

        # 市場連動性（β）の簡易代用として日経平均の移動平均乖離などを入れるのが理想ですが
        # ここでは個別銘柄の「直近の勢いの変化」を強調します
        df["Momentum_Change"] = df["ret1"] - df["ret5"] / 5

        # ローソク足
        df["Bull"] = (close > df["Open"]).astype(int)
        df["BigBull"] = ((close - df["Open"]) / df["Open"].replace(0, np.nan) > Config.BIG_CANDLE_THRESHOLD).astype(int)
        df["BigBear"] = ((df["Open"] - close) / df["Open"].replace(0, np.nan) > Config.BIG_CANDLE_THRESHOLD).astype(int)
        
        # 財務・イベント特徴量
        if Config.USE_EVENT_FEATURES:
            if fundamentals:
                df["Days_To_Earnings"] = fundamentals.get(
                    "days_to_earnings",
                    Config.DEFAULT_DAYS_TO_EARNINGS
                )
            else:
                df["Days_To_Earnings"] = Config.DEFAULT_DAYS_TO_EARNINGS

        # マクロ特徴量
        if Config.USE_MACRO_FEATURES:
            if macro_df is not None and not macro_df.empty:
                df = df.join(macro_df, how="left").ffill()

            if "Macro_VXJ" not in df.columns:
                df["Macro_VXJ"] = Config.DEFAULT_MACRO_VXJ

            if "Macro_JPY" not in df.columns:
                df["Macro_JPY"] = Config.DEFAULT_MACRO_JPY

            df["Macro_VXJ"] = df["Macro_VXJ"].fillna(
                Config.DEFAULT_MACRO_VXJ
            )
            df["Macro_JPY"] = df["Macro_JPY"].fillna(
                Config.DEFAULT_MACRO_JPY
            )

        # 無限大をNaNに変換
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # 指標が計算できていない初期の行（SMA75などがNaNの期間）を削除してから、残りを0埋め
        # 新しい特徴量もNaNになりうるので、dropnaのsubsetに追加
        required_cols = []
        
        if Config.USE_TECHNICAL_FEATURES:
            required_cols += [
                "SMA200",
                "Slope20",
                "RelativeStrength",
                "High20_Distance",
            ]

        if Config.USE_VOLUME_FEATURES:
            required_cols += [
                "UpVolumeShare",
            ]
        
        if Config.USE_EVENT_FEATURES:
            required_cols += [
                "Days_To_Earnings",
            ]
        
        if Config.USE_MACRO_FEATURES:
            required_cols += [
                "Macro_VXJ",
                "Macro_JPY",
            ]
        
        df = df.dropna(subset=required_cols)
        
        return df.fillna(0).replace([np.inf, -np.inf], 0)

    @staticmethod
    def add_target_label(df: pd.DataFrame) -> pd.DataFrame:
        
        """
        学習用：AIに「正解」を教えるためのラベルを作成します。
        「出来高が静かな状態（仕込み時）から5日以内に急騰したケース」のみを正解と定義します。
        これにより、爆上げした後の銘柄ではなく、爆上げ前の予兆を学習させます。
        """
        # 実際の購入価格：翌営業日の始値
        entry_price = df["Open"].shift(-1)

        # 翌営業日から5営業日以内の最大上昇率
        indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=5)
        future_max = df["High"].shift(-1).rolling(
            window=indexer,
            min_periods=5
        ).max()
        future_gain = future_max / entry_price - 1

        # 翌営業日から10営業日以内の最大上昇率
        indexer10 = pd.api.indexers.FixedForwardWindowIndexer(
            window_size=10
        )
        future_max10 = df["High"].shift(-1).rolling(
            window=indexer10,
            min_periods=10
        ).max()
        future_gain10 = future_max10 / entry_price - 1

        # 購入から5営業日後の終値リターン
        future_close5 = df["Close"].shift(-5)
        future_close_gain = future_close5 / entry_price - 1

        # 購入から5営業日以内の最大下落率
        future_min = df["Low"].shift(-1).rolling(
            window=indexer,
            min_periods=5
        ).min()
        future_drawdown = future_min / entry_price - 1

        # 購入から10営業日以内の最大下落率
        future_min10 = df["Low"].shift(-1).rolling(
            window=indexer10,
            min_periods=10
        ).min()
        future_drawdown10 = future_min10 / entry_price - 1

        # 購入から10営業日後の終値リターン
        future_10d_gain = df["Close"].shift(-10) / entry_price - 1
        
        

        # ===== 翌営業日始値買い・ATR損切りバックテスト =====
        def calc_stop_backtest(horizon):
            entry_price = df["Open"].shift(-1)

            # 現行LINE表示の損切り価格と同じ計算
            stop_price = df["Close"] * (
                1 - df["atr_ratio"] * Config.STOPLOSS_ATR_MULT
            )

            exit_price = pd.Series(
                np.nan,
                index=df.index,
                dtype=float
            )
            stop_hit = pd.Series(
                False,
                index=df.index
            )

            for day in range(1, horizon + 1):
                future_open = df["Open"].shift(-day)
                future_low = df["Low"].shift(-day)

                active = (
                    (~stop_hit)
                    & future_open.notna()
                    & future_low.notna()
                )

                # 始値が損切り価格以下なら始値で売却
                gap_hit = (
                    active
                    & (future_open <= stop_price)
                )

                # 始値は損切り価格より上だが、安値が到達した場合
                touch_hit = (
                    active
                    & (~gap_hit)
                    & (future_low <= stop_price)
                )

                if day == 1:
                    # 買いと同じ始値で損切りになるケース
                    exit_price.loc[gap_hit] = entry_price.loc[gap_hit]
                else:
                    exit_price.loc[gap_hit] = future_open.loc[gap_hit]

                exit_price.loc[touch_hit] = stop_price.loc[touch_hit]

                stop_hit |= gap_hit | touch_hit

            # 損切りされなければ期間最終日の終値で売却
            exit_price = exit_price.fillna(
                df["Close"].shift(-horizon)
            )

            return (
                exit_price / entry_price - 1,
                stop_hit.astype(float)
            )

        stop_return5, stop_hit5 = calc_stop_backtest(5)
        stop_return10, stop_hit10 = calc_stop_backtest(10)
        # ===== バックテスト計算ここまで =====

        # 仕込み時の条件（現在が静かであること）
        # 1. 急騰予兆パターン（初動検知版）
        is_precursor = (
            # 出来高はまだ平均付近
            (
                df["VolRatio"].between(
                    Config.PRECURSOR_VOL_MIN,
                    Config.PRECURSOR_VOL_MAX
                )
            )
        
            # 上昇前のもみ合いを許容
            & (
                df["ret5"].between(
                    Config.PRECURSOR_RET5_MIN,
                    Config.PRECURSOR_RET5_MAX
                )
            )
        
            # ボラ収縮（少し緩和）
            & (df["VolVCP"] < Config.PRECURSOR_VOLVCP_MAX)
        
            # RSIは少し広げる
            & (
                df["RSI"].between(
                    Config.PRECURSOR_RSI_MIN,
                    Config.PRECURSOR_RSI_MAX
                )
            )
        
            # ステージ2以上
            & (df["Stage2_Score"] >= Config.PRECURSOR_STAGE2_SCORE_MIN)
        
            # 20日線は横ばい以上
            & (df["Slope20"] > Config.PRECURSOR_SLOPE20_MIN)
        
            # ゴールデンクロス直前も許容
            & (df["SlopeCross"] > Config.PRECURSOR_SLOPECROSS_MIN)
        
            # 25日線付近
            & (
                df["Bias25"].between(
                    Config.PRECURSOR_BIAS25_MIN,
                    Config.PRECURSOR_BIAS25_MAX
                )
            )
        )
        
        logger.info(f"is_precursor={int(is_precursor.sum()):,}")
        
        # 2. トレンド継続パターン: すでに動き出しているが、過熱しすぎていない
        is_trend = (
            (
                df["VolRatio"].between(
                    Config.TREND_VOL_MIN,
                    Config.TREND_VOL_MAX
                )
            )
            & (
                df["ret5"].between(
                    Config.TREND_RET5_MIN,
                    Config.TREND_RET5_MAX
                )
            )
            & (df["RSI"] < Config.TREND_RSI_MAX)
            & (df["Stage2_Score"] >= Config.PRECURSOR_STAGE2_SCORE_MIN)
            & (df["Slope10"] > Config.TREND_SLOPE10_MIN)
        )

        logger.info(f"is_trend={int(is_trend.sum()):,}")
        
        # 未来のパフォーマンス条件
        # A. 初動ブレイクアウト判定
        will_breakout = (
            # 5営業日以内に3%以上上昇
            (future_gain >= Config.BREAKOUT_GAIN_MIN)
        
            # 5日後も1%以上維持
            & (future_close_gain >= Config.BREAKOUT_CLOSE_GAIN_MIN)
        
            # 急騰し過ぎは除外
            & (future_gain <= Config.BREAKOUT_GAIN_MAX)
        )

        # B. 10日後も価格が維持または上昇している（長期持続性）
        will_sustain = (
            (future_10d_gain >= Config.SUSTAIN_10D_GAIN_MIN)
            &
            (future_close_gain >= Config.SUSTAIN_CLOSE_GAIN_MIN)
        )
        
        # C. 逆行リスクをATRの2.5倍まで許容
        is_clean_move = (
            future_drawdown > -(
                df["atr_ratio"] * Config.CLEAN_MOVE_ATR_MULT
            ).clip(
                lower=Config.CLEAN_MOVE_DRAWDOWN_MIN,
                upper=Config.CLEAN_MOVE_DRAWDOWN_MAX
            )
        )

        # いずれかのセットアップ条件を満たし、かつ未来で上昇したものを正解とする
        is_setup = (
            (is_precursor | is_trend)
            &
            (df["Slope20"] > Config.SETUP_SLOPE20_MIN)
            &
            (df["SMA25"] <= df["SMA75"] * Config.SETUP_SMA75_RATIO)
        )

        logger.info(f"is_setup={int(is_setup.sum()):,}")
        
        
        eval_data = pd.DataFrame({
            "NextOpenGap": (
                df["Open"].shift(-1) / df["Close"] - 1
            ),
            "MACD_MaxGain_5D": future_gain,
            "MACD_MaxGain_10D": future_gain10,
            "Future_Close_Gain_5D": future_close_gain,
            "Future_Close_Gain_10D": future_10d_gain,
            "Future_MaxDrawdown_5D": future_drawdown,
            "Future_MaxDrawdown_10D": future_drawdown10,
            "Stop_Return_5D": stop_return5,
            "Stop_Return_10D": stop_return10,
            "Stop_Hit_5D": stop_hit5,
            "Stop_Hit_10D": stop_hit10
        }, index=df.index)
        
        # ★ここから追加
        setup_ok = is_setup
        breakout_ok = setup_ok & will_breakout
        sustain_ok = breakout_ok & will_sustain
        clean_ok = sustain_ok & is_clean_move
        # ★ここまで追加

        # 両方の条件を満たすものを「質の高い初動」のみ学習させる
        df["Target"] = np.where(
            future_10d_gain.notna(),
            clean_ok.astype(int),
            np.nan
        )

        # ===== breakoutの内訳を確認 =====
        breakout_gain = (
            future_gain >= Config.BREAKOUT_GAIN_MIN
        ).sum()
        
        breakout_hold = (
            (future_gain >= Config.BREAKOUT_GAIN_MIN)
            &
            (future_close_gain >= Config.BREAKOUT_CLOSE_GAIN_MIN)
        ).sum()
        
        logger.info(
            f"Breakout内訳: "
            f"future_gain>=3%={breakout_gain:,} "
            f"→ close維持={breakout_hold:,}"
        )
        # ============================
        
        stats = {
            "setup": int(setup_ok.sum()),
            "breakout": int(breakout_ok.sum()),
            "sustain": int(sustain_ok.sum()),
            "clean": int(clean_ok.sum()),
            "target": int(df["Target"].fillna(0).sum()),
            "_eval_data": eval_data,
            "breakout_gain": int(
                (future_gain >= Config.BREAKOUT_GAIN_MIN).sum()
            ),
            "breakout_hold": int(
                (
                    (future_gain >= Config.BREAKOUT_GAIN_MIN)
                    &
                    (future_close_gain >= Config.BREAKOUT_CLOSE_GAIN_MIN)
                ).sum()
            )
        }
        
        return df, stats

# =========================================================
# Data Management
# =========================================================
class DatabaseManager:
    """
    ローカルデータベース（DuckDB）への接続と、Yahoo Financeからのデータ取得を管理するクラスです。
    株価データの保存・読み込みを一手に引き受けます。
    """
    def __init__(self, db_path: str):
        self.db_path = db_path

    def _get_connection(self):
        """データベースへの接続を取得します。"""
        return duckdb.connect(self.db_path)

    def get_market_regime(self) -> bool:
        """
        日経平均(^N225)のデータを取得し、市場全体が上昇トレンド(SMA75以上)か判定します。
        """
        try:
            n225 = yf.download("^N225", period="150d", progress=False)
            if n225.empty:
                return True # 取得失敗時は安全のためTrue
            
            close = n225["Close"]
            # 1銘柄のみの場合のSeries変換
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
                
            sma75 = close.rolling(75).mean().iloc[-1]
            current = close.iloc[-1]
            return current > sma75
        except Exception as e:
            logger.error(f"地合い判定エラー: {e}")
            return True

    def update_macro_data_jp(self) -> pd.DataFrame:
        """
        日本株向けのマクロ経済指標（日経平均ボラティリティ・インデックス、USD/JPY）を更新します。
        """
        logger.info("マクロデータの更新中...")
        dfs = []
        
        tickers = {
            "VXJ": ["^JNIV", "^VIX"], # 日経VIがダメなら米国VIXを試す
            "JPY": ["JPY=X"]
        }

        for name, ticker_list in tickers.items():
            d = pd.Series(dtype='float64')
            for ticker in ticker_list:
                data = yf.download(ticker, period="2y", progress=False, timeout=10)
                if not data.empty:
                    d = data["Close"]
                    if isinstance(d, pd.DataFrame):
                        d = d.iloc[:, 0]
                    break # 取得できたら次の項目へ
                else:
                    logger.warning(f"マクロデータ取得失敗: {ticker} はデータがありませんでした。")

            if d.empty:
                continue
            
            # FeatureFactoryが期待する名称に合わせる (例: VXJ -> Macro_VXJ)
            d.name = f"Macro_{name}"
            dfs.append(d)
        
        if not dfs:
            logger.warning("すべてのマクロデータ取得に失敗しました。デフォルト値を使用します。")
            # 全て失敗した場合、ダミーのDataFrameを返す
            return pd.DataFrame(columns=[f"Macro_{k}" for k in Config.MACRO_TICKERS_JP.keys()])

        # 全てのSeriesを結合し、欠損値を前方補完
        macro_df = pd.concat(dfs, axis=1).ffill()
        macro_df.index.name = "date" # インデックス名を 'date' に設定
        return macro_df

    def update_prices(self, symbols_df: pd.DataFrame):
        """
        銘柄リストに基づいて、最新の株価をYahoo Financeからダウンロードし、
        データベースに一括で保存（INSERT OR IGNORE）します。
        """
        logger.info("DuckDB価格更新開始...")
        codes = symbols_df["コード"].tolist()
        failed_codes = []
        total_processed_symbols = 0

        # デバッグ用：ファイル存在確認
        if os.path.exists(self.db_path):
            logger.info(f"既存のDBファイルを検出: {self.db_path} ({os.path.getsize(self.db_path)} bytes)")
        else:
            logger.info("既存のDBファイルが見つかりません。新規作成します。")

        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prices (
                    code TEXT, date DATE, open DOUBLE, high DOUBLE, 
                    low DOUBLE, close DOUBLE, volume DOUBLE, PRIMARY KEY (code, date)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prices_date ON prices (date)")
            
            # データベースに既にデータがあるか確認
            try:
                res = conn.execute("SELECT COUNT(*) FROM prices").fetchone()
                has_data = res[0] > 0
                logger.info(f"現在のDB内レコード数: {res[0]}件")
                min_date, max_date = conn.execute("""
                    SELECT MIN(date), MAX(date)
                    FROM prices
                """).fetchone()
                
                logger.info(f"DB保存期間: {min_date} ～ {max_date}")
                
            except Exception:
                has_data = False
                
            if has_data:
                period_setting = "2y"
                logger.info("データ取得モード：直近2年を再取得")
            else:
                period_setting = "20y"
                logger.info("データ取得モード：初回20年取得")
            
            # 直近データ削除済みかどうか
            delete_done = False
            
            # ※ delete_done フラグは廃止（バッチ単位でスコープするため不要）
                        
            batch_size = 100
            for i in range(0, len(codes), batch_size):
                batch_codes = codes[i:i+batch_size]
                tickers = " ".join([f"{c}.T" for c in batch_codes])
                
                try:
                    df = yf.download(
                        tickers,
                        period=period_setting,
                        group_by="ticker",
                        progress=False,
                        threads=True,
                        timeout=20 # Add timeout to prevent indefinite hangs
                    )
                    if df.empty: continue

                    # 1銘柄のみの場合、MultiIndexにならないケースがあるための正規化
                    # これを行わないと、最後のバッチ（端数）がスキップされる可能性があります。
                    if not isinstance(df.columns, pd.MultiIndex) and len(batch_codes) == 1:
                        symbol = f"{batch_codes[0]}.T"
                        df.columns = pd.MultiIndex.from_product([[symbol], df.columns])

                    dfs_to_insert = []
                    for code in batch_codes:
                        symbol = f"{code}.T"
                        if symbol not in df.columns.get_level_values(0):
                            failed_codes.append(symbol)
                            continue
                        
                        df_s = df[symbol].dropna().reset_index()
                        if df_s.empty:
                            continue
                        
                        # 列名を小文字に統一
                        df_s.columns = [str(c).lower().replace(" ", "_") for c in df_s.columns]
                        
                        # Adj Close がある場合は削除
                        if "adj_close" in df_s.columns:
                            df_s = df_s.drop(columns=["adj_close"])
                        
                        df_s["code"] = code
                        
                        dfs_to_insert.append(
                            df_s[["code", "date", "open", "high", "low", "close", "volume"]]
                        )
                    
                    if dfs_to_insert:
                        merged = pd.concat(dfs_to_insert)
                        
                        oldest_date = merged["date"].min()
                        # このバッチで実際に取得できた銘柄コードのみを削除・更新対象にする
                        # （他バッチの成否に依存させないため）
                        batch_codes_fetched = merged["code"].unique().tolist()

                        # DELETEとINSERTを1つのトランザクションにまとめ、
                        # 途中で例外が発生しても「削除だけ実行されて挿入されない」
                        # 中途半端な状態がDBに残らないようにする
                        conn.execute("BEGIN TRANSACTION")
                        try:
                            if has_data:
                                delete_count = conn.execute("""
                                    SELECT COUNT(*)
                                    FROM prices
                                    WHERE code IN ? AND date >= ?
                                """, [batch_codes_fetched, oldest_date]).fetchone()[0]
                            
                                if Config.DEBUG_DELETE_LOG:
                                    logger.info(
                                        f"{oldest_date.date()}以降のデータを削除します"
                                        f"（対象銘柄:{len(batch_codes_fetched)}件, 対象レコード:{delete_count:,}件）"
                                    )
                        
                                conn.execute("""
                                    DELETE FROM prices
                                    WHERE code IN ? AND date >= ?
                                """, [batch_codes_fetched, oldest_date])
                                # delete_done は不要になったため削除                   
                    
                            conn.register("tmp_df", merged)
                    
                            conn.execute("""
                            INSERT INTO prices (
                                code,
                                date,
                                open,
                                high,
                                low,
                                close,
                                volume
                            )
                            SELECT
                                code,
                                date,
                                open,
                                high,
                                low,
                                close,
                                volume
                            FROM tmp_df
                        
                            ON CONFLICT(code,date)
                            DO UPDATE SET
                        
                                open=excluded.open,
                                high=excluded.high,
                                low=excluded.low,
                                close=excluded.close,
                                volume=excluded.volume
                            """)                    
                            conn.unregister("tmp_df")
                            # ★ここまで成功して初めて確定させる
                            conn.execute("COMMIT")                    
                            total_processed_symbols += len(dfs_to_insert)
                        
                        except Exception as e:
                            # DELETEのみ成功しINSERTが失敗した場合でも、ここで巻き戻す
                            conn.execute("ROLLBACK")
                            logger.error(
                                f"Batch {i} のDELETE/INSERT処理に失敗したため、"
                                f"このバッチの変更を取り消しました: {e}"
                            )
                            failed_codes.extend([f"{c}.T" for c in batch_codes])
                            continue  # ← 次のバッチへ

                    if Config.DEBUG_BATCH_LOG:
                        logger.info(
                            f"Batch {i}-{i+len(batch_codes)-1} processed. "
                            f"Inserted/updated {len(dfs_to_insert)} symbols."
                        )
                    time.sleep(1)  # Yahoo APIのレートリミットを回避するための待機
                except Exception as e:
                    logger.error(f"Batch {i} download error: {e}")
            
            logger.info(f"株価データの更新完了: 合計 {total_processed_symbols} 銘柄を処理しました。")

            # 古いデータのクリーンアップ（20年分を維持）
            logger.info("20年保存期間のクリーンアップを実行中...")
            conn.execute(
                "DELETE FROM prices WHERE date < CURRENT_DATE - INTERVAL 20 YEAR"
            )

        if failed_codes:
            logger.warning(f"取得失敗銘柄数: {len(failed_codes)} (例: {failed_codes[:5]}...)")

    def load_all_data(self, symbols_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """データベースから指定された銘柄の過去400日分程度のデータを一括で読み込みます。"""
        codes = symbols_df["コード"].tolist()
        if not codes:
            return {}

        if not os.path.exists(self.db_path):
            return {}

        query = """
            SELECT code, date, open as Open, high as High, low as Low, close as Close, volume as Volume
            FROM prices 
            WHERE code IN ? 
              AND date >= CURRENT_DATE - INTERVAL 3 YEAR
            ORDER BY code, date
        """
        with self._get_connection() as conn:
            df = conn.execute(query, [codes]).df()
        
        if df.empty:
            return {}

        # code列を確実に文字列型にキャストし、数値推論による先頭ゼロの欠落 (e.g. "0001" -> 1) を防止
        df["code"] = df["code"].astype(str)

        return {f"{code.zfill(4)}.T": group.set_index("date") for code, group in df.groupby("code")}

    def fetch_fundamentals(self, ticker: str) -> Dict:
        """
        財務データ（決算発表日までの日数）を取得します。
        """
        try:
            t = yf.Ticker(ticker)
            
            # 決算日までの日数を取得
            days_to_earnings = 30 # デフォルト値
            calendar = t.calendar
            if calendar is not None:
                next_event_date = None
                # DataFrameで返る場合と辞書で返る場合の両方に対応
                if isinstance(calendar, pd.DataFrame) and not calendar.empty:
                    next_event_date = calendar.iloc[0, 0]
                elif isinstance(calendar, dict):
                    ed = calendar.get('Earnings Date')
                    if ed and isinstance(ed, list) and len(ed) > 0:
                        next_event_date = ed[0]
                
                if isinstance(next_event_date, (pd.Timestamp, datetime)):
                    days_to_earnings = (next_event_date.date() - datetime.now().date()).days
            
            return {"days_to_earnings": days_to_earnings}
        except Exception as e:
            logger.warning(f"財務データ取得失敗 for {ticker}: {e}")
            return {"days_to_earnings": 30} # 取得失敗時はデフォルト値

# =========================================================
# Notification
# =========================================================
def send_line(message: str):
    """
    分析結果やシステムエラーを、LINE Messaging APIを通じて
    指定したユーザーのLINEにプッシュ通知します。
    """
    if not Config.LINE_ACCESS_TOKEN or not Config.LINE_USER_ID:
        logger.warning("LINE設定が不足しています。")
        return

    url = "https://api.line.me/v2/bot/message/push"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {Config.LINE_ACCESS_TOKEN}"}
    data = {"to": Config.LINE_USER_ID, "messages": [{"type": "text", "text": message}]}
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=15)
        if response.status_code != 200: logger.error(f"LINE送信失敗: {response.text}")
    except Exception as e:
        logger.error(f"LINE送信エラー: {e}")

# =========================================================
# Core Screener Logic
# =========================================================
class StockScreener:
    """
    スクリーニングの全体工程（ワークフロー）を制御するメインクラスです。
    データの更新、特徴量計算、モデルの準備、AI推論、通知の順に実行します。
    """
    def __init__(self):
        self.db = DatabaseManager(Config.DB_PATH)
        self.factory = FeatureFactory()
        self.model = None
        self.return_model = None

    def run(self):
        """スクリーニングの全工程を順番に実行します。"""
        logger.info("=== スクリーニング開始 ===")
        symbols = self._load_symbols()

        # 地合いチェック
        is_market_good = self.db.get_market_regime()
        if not is_market_good:
            logger.warning("【注意】地合いが悪化しています（日経平均が75日線以下）。厳選モードで動作します。")
            # 地合いが悪い時は閾値を上げる
            current_threshold = Config.THRESHOLD_STRICT
        else:
            current_threshold = Config.THRESHOLD_NORMAL

        run_diagnostics = (
            os.getenv("RUN_REVERSAL_DIAGNOSTICS", "0") == "1"
        )
        
        if run_diagnostics:
            logger.info(
                "手動検証モード：通常用の特徴量生成と"
                "財務・マクロ情報取得をスキップします。"
            )
            macro_df = None
        else:
            macro_df = self.db.update_macro_data_jp()

        self.db.update_prices(symbols)
        all_data = self.db.load_all_data(symbols)

        # 通常運用時だけ推論用の特徴量を生成
        if not run_diagnostics:
            processed_data = self._parallel_feature_engineering(
                all_data, macro_df
            )
        
        # モデル準備
        if not self._prepare_model(all_data):
            logger.error("モデルの準備に失敗したため、スクリーニングを中断します。")
            send_line("【システム通知】AIモデルの準備に失敗しました。データ量を確認してください。")
            return

        # 手動検証モードでは通常の推論・通知を実行しない
        if os.getenv("RUN_REVERSAL_DIAGNOSTICS", "0") == "1":
            logger.info(
                "手動検証モードのため、通常の推論・LINE通知をスキップします。"
            )
            return
        
        # 推論とランキング
        buy_results, sell_results, max_prob = self._inference(processed_data, current_threshold)
        
        # 結果通知
        self._notify((buy_results, sell_results), symbols, is_market_good, max_prob)

    def _load_symbols(self) -> pd.DataFrame:
        """JPXの銘柄リストCSVを読み込み、対象とする市場（プライム等）で絞り込みます。"""
        if not os.path.exists("japan_stocks_jpx.csv"):
            logger.error("japan_stocks_jpx.csv が見つかりません。")
            raise FileNotFoundError("japan_stocks_jpx.csv")
        df = pd.read_csv("japan_stocks_jpx.csv", dtype=str)
        df.columns = df.columns.str.strip()
        df["市場"] = df["市場・商品区分"].str.extract(r"(プライム|スタンダード|グロース)")
        return df[df["市場"].isin(Config.TARGET_MARKETS)][["コード", "銘柄名", "市場"]].dropna()

    def _parallel_feature_engineering(self, all_data: Dict, macro_df: pd.DataFrame) -> Dict:
        """【高速化版】決算日データを事前に一括取得してマージします"""
        logger.info(f"特徴量生成と財務・マクロ指標の統合を開始... (対象: {len(all_data)} 銘柄)")
        
        ticker_list = list(all_data.keys())
        earnings_cache = self._fetch_all_fundamentals_batch(ticker_list)
        
        # 銘柄ごとの特徴量計算は互いに独立しているため、joblibで並列実行する
        # （train_worker側の学習処理と同様のパターン）
        results = Parallel(n_jobs=-1)(
            delayed(self._feature_worker)(
                s, d, earnings_cache.get(s, {"days_to_earnings": 30}), macro_df,
            )
            for s, d in all_data.items()
        )
        results = [r for r in results if r is not None]

        processed_data = {r[0]: r[1] for r in results if r is not None}
        logger.info(f"指標の統合が完了しました。処理済み銘柄数: {len(processed_data)}")
        return processed_data

    def _fetch_all_fundamentals_batch(self, tickers: List[str]) -> Dict[str, Dict]:
        """yfinanceの制限を回避しつつ、複数銘柄の決算スケジュールを100件ずつ一括取得するメソッド"""
        logger.info("決算スケジュールのバッチ取得を開始します...")
        earnings_map = {}
        
        batch_size = 100
        for i in range(0, len(tickers), batch_size):
            batch = tickers[i:i+batch_size]
            
            try:
                yf_tickers = yf.Tickers(" ".join(batch))
                for ticker_name in batch:
                    try:
                        t = yf_tickers.tickers[ticker_name]
                        calendar = t.calendar
                        days_to_earnings = 30
                        
                        if calendar is not None:
                            next_event_date = None
                            if isinstance(calendar, pd.DataFrame) and not calendar.empty:
                                next_event_date = calendar.iloc[0, 0]
                            elif isinstance(calendar, dict):
                                ed = calendar.get('Earnings Date')
                                if ed and isinstance(ed, list) and len(ed) > 0:
                                    next_event_date = ed[0]
                            
                            if isinstance(next_event_date, (pd.Timestamp, datetime)):
                                days_to_earnings = (next_event_date.date() - datetime.now().date()).days
                        
                        earnings_map[ticker_name] = {"days_to_earnings": days_to_earnings}
                    except Exception:
                        earnings_map[ticker_name] = {"days_to_earnings": 30}
                        
                time.sleep(0.5)
                if (i + batch_size) % 500 == 0 or (i + batch_size) >= len(tickers):
                    logger.info(
                        f"決算データ取得進捗: {min(i + batch_size, len(tickers))}/{len(tickers)}"
                    )
                
            except Exception as e:
                logger.error(f"決算バッチ {i} の取得中にエラーが発生しました: {e}")
                for ticker_name in batch:
                    earnings_map[ticker_name] = {"days_to_earnings": 30}
                    
        return earnings_map

    def _feature_worker(self, symbol, df, fundamentals: Dict = None, macro_df: pd.DataFrame = None):
        """個別の銘柄の特徴量計算ワーカー関数"""
        if len(df) < 80:
            return None
        
        now_jst = datetime.now(timezone.utc) + timedelta(hours=9)

        # 呼び出し元(all_data)の元データを書き換えないよう、
        # このワーカー内で使うdfは明示的にコピーしてから加工する
        df = df.copy()     
        
        # 9:00〜9:15の間は価格が極めて不安定（寄り付きノイズ）なため、当日データが含まれている場合は除外
        if now_jst.hour == 9 and now_jst.minute < 15:
            if df.index[-1].date() == now_jst.date():
                df = df.iloc[:-1]
                # 必要本数を満たすか再確認
                if len(df) < 80:
                    return None
        # 9:15以降もCloseの書き換えは行わない
        # （OpenをCloseに代入するとOHLCの整合性が崩れるため削除。
        #   当日の行はそのまま生データとして計算に使う）
        
        feat_df = self.factory.calculate_metrics(df, fundamentals, macro_df)
        if len(feat_df) < 10:
            return None
        return symbol, feat_df.iloc[-1]

    def _prepare_model(self, all_data: Dict) -> bool:
        """
        AIモデル（RandomForest）を準備します。
        前回の学習から一定期間が経過している場合は再学習を行い、
        そうでなければ保存されたモデルファイルを読み込みます。
        """
        def train_worker(symbol, df):
            if len(df) < 120: return None # 過去データが少ない銘柄は学習から除外
            logger.debug(f"Preparing training features for {symbol}")
            # 学習時は財務データとマクロデータは利用しない（またはデフォルト値）
            feat_df = self.factory.calculate_metrics(
                df,
                fundamentals={"days_to_earnings": 30},
                macro_df=None
            )
            feat_df, stats = self.factory.add_target_label(feat_df)
            # 特徴量計算後の有効データが少ない銘柄は、学習の質を下げるため除外
            if len(feat_df) < 30:
                return None
            # 学習に必要なカラムのみを抽出してメモリを節約
            cols = self.factory.FEATURE_COLS + [
                "Target",
                "Close",
                "BB_STD"
            ]
            
            train_df = feat_df.iloc[:-5][cols]
            
            # Targetが存在しない行は学習対象から除外
            train_df = train_df.dropna(subset=["Target"])
            
            eval_data = stats.pop("_eval_data")

            # 異常リターン銘柄の実株価を12営業日分確認
            abnormal_targets = {
                "4722.T": "2026-12-08",
                "3676.T": "2026-11-26",
                "2997.T": "2026-12-01",
            }

            if symbol in abnormal_targets:
                target_date = pd.Timestamp(
                    abnormal_targets[symbol]
                )

                raw_prices = df[
                    ["Open", "High", "Low", "Close", "Volume"]
                ].copy()

                raw_prices.index = pd.to_datetime(
                    raw_prices.index
                ).normalize()

                positions = np.flatnonzero(
                    raw_prices.index == target_date
                )

                if len(positions) == 0:
                    logger.warning(
                        f"【異常銘柄価格確認】{symbol} "
                        f"{target_date.date()} のデータがありません"
                    )
                else:
                    pos = positions[0]
                    price_window = raw_prices.iloc[pos:pos + 12]

                    logger.warning(
                        f"【異常銘柄の実株価】{symbol} "
                        f"基準日={target_date.date()}\n"
                        + price_window.to_string()
                    )
            
            # AI予測順位の検証用データを保持
            train_df = train_df.copy()
            train_df["Symbol"] = symbol

            eval_cols = [
                "NextOpenGap",
                "MACD_MaxGain_5D",
                "MACD_MaxGain_10D",
                "Future_Close_Gain_5D",
                "Future_Close_Gain_10D",
                "Future_MaxDrawdown_5D",
                "Future_MaxDrawdown_10D",
                "Stop_Return_5D",
                "Stop_Return_10D",
                "Stop_Hit_5D",
                "Stop_Hit_10D"
            ]

            train_df[eval_cols] = eval_data.loc[
                train_df.index,
                eval_cols
            ]

            return train_df, stats
            
        # モデルの読み込みと整合性チェック
        need_training = False
        reason = ""

        run_diagnostics = (
            os.getenv("RUN_REVERSAL_DIAGNOSTICS", "0") == "1"
        )
        
        if (
            not os.path.exists(Config.MODEL_PATH)
            or not os.path.exists(Config.RETURN_MODEL_PATH)
        ):
            need_training = True
            reason = "分類モデルまたは回帰モデルが存在しません"

        else:
            try:
                self.model = joblib.load(Config.MODEL_PATH)
                self.return_model = joblib.load(
                    Config.RETURN_MODEL_PATH
                )
                if getattr(self.model, "target_version", 0) != 2:
                    need_training = True
                    reason = "教師ラベル仕様変更（翌営業日始値基準）"
                    logger.warning(reason)
                # 保存から一定期間経過したら再学習
                if (
                    datetime.now()
                    - datetime.fromtimestamp(os.path.getmtime(Config.MODEL_PATH))
                ).days >= Config.RETRAIN_DAYS:
                    need_training = True
                    reason = (
                        f"モデル有効期限切れ "
                        f"({Config.RETRAIN_DAYS}日)"
                    )
        
                trained_features = []
        
                if hasattr(self.model, "feature_names_in_"):
                    trained_features = list(self.model.feature_names_in_)
        
                elif hasattr(self.model, "calibrated_classifiers_"):
                    est = self.model.calibrated_classifiers_[0].estimator
                    if hasattr(est, "feature_names_in_"):
                        trained_features = list(est.feature_names_in_)
        
                if trained_features != self.factory.FEATURE_COLS:

                    logger.info(f"保存モデル特徴量: {trained_features}")
                    logger.info(f"現在の特徴量: {self.factory.FEATURE_COLS}")
                    
                    need_training = True
                    reason = (
                        f"特徴量変更 "
                        f"({len(trained_features)}→"
                        f"{len(self.factory.FEATURE_COLS)})"
                    )
                
                    logger.warning(
                        f"特徴量構成の変更を検知しました"
                        f"（旧:{len(trained_features)}種 -> 新:{len(self.factory.FEATURE_COLS)}種）"
                    )
        
            except Exception as e:
                logger.warning(
                    f"モデルチェック中にエラーが発生しました: {e}"
                )
                need_training = True
                reason = "モデル読込失敗"

        diagnostics_only = run_diagnostics

        if need_training or run_diagnostics:
            if need_training:
                logger.info(
                    f"モデルを新規学習します。理由: {reason}"
                )
            else:
                logger.info(
                    "手動検証モード：モデルを再学習せず検証を実行します。"
                )
            
            # 学習データの準備を並列化
            if run_diagnostics:
                logger.info(
                    "検証モード：並列処理を使わず、銘柄ごとに順次処理します。"
                )
                results = (
                    train_worker(s, d)
                    for s, d in all_data.items()
                )
            else:
                results = Parallel(n_jobs=2)(
                    delayed(train_worker)(s, d)
                    for s, d in all_data.items()
                )
            training_dfs = []
            
            total_stats = {
                "setup": 0,
                "breakout": 0,
                "sustain": 0,
                "clean": 0,
                "target": 0,
                "breakout_gain": 0,
                "breakout_hold": 0
            }
            
            for r in results:
                if r is None:
                    continue
            
                df_train, stats = r
                training_dfs.append(df_train)
            
                total_stats["setup"] += stats["setup"]
                total_stats["breakout"] += stats["breakout"]
                total_stats["sustain"] += stats["sustain"]
                total_stats["clean"] += stats["clean"]
                total_stats["target"] += stats["target"]
                total_stats["breakout_gain"] += stats["breakout_gain"]
                total_stats["breakout_hold"] += stats["breakout_hold"]
                
            if Config.DEBUG_TARGET_LOG:
                logger.info(f"学習対象銘柄数: {len(training_dfs)}")
            if Config.DEBUG_TARGET_LOG:
                logger.info(
                    "Target絞り込み: "
                    f"setup={total_stats['setup']:,}"
                    f" → breakout={total_stats['breakout']:,}"
                    f" → sustain={total_stats['sustain']:,}"
                    f" → clean={total_stats['clean']:,}"
                )
            
            if Config.DEBUG_TARGET_LOG:
                logger.info(f"最終Target=1: {total_stats['target']:,}")
            if Config.DEBUG_TARGET_LOG:
                logger.info(
                    f"Breakout内訳: "
                    f"future_gain>=3%={total_stats['breakout_gain']:,} "
                    f"→ close維持={total_stats['breakout_hold']:,}"
                )
            
            if not training_dfs:
                logger.error("学習に使用できる有効なデータがありませんでした。")
                return False

            # 全銘柄を日付順にソートすることで、TimeSeriesSplitが「過去から未来」を正しく分割できるようにする
            full_train = pd.concat(training_dfs).sort_index().dropna(subset=["Target"])

            logger.info(f"Target作成後データ件数: {len(full_train):,}")
            
            X = full_train[self.factory.FEATURE_COLS]
            y = full_train["Target"]
            y_return = full_train["Future_Close_Gain_10D"].astype(float)

            if Config.DEBUG_FEATURE_LOG:
                logger.info(f"特徴量作成後データ件数: {len(full_train):,}")
            if Config.DEBUG_FEATURE_LOG:
                logger.info(f"特徴量数: {len(FeatureFactory.FEATURE_COLS)}")

            if Config.DEBUG_FEATURE_LOG:
                logger.info(f"特徴量数: {len(FeatureFactory.FEATURE_COLS)}")
            
                logger.info(
                    "使用特徴量一覧:\n%s",
                    FeatureFactory.FEATURE_COLS
                )
            
                cols = [
                    c for c in [
                        "GapRate",
                        "Days_To_Earnings",
                        "Macro_VXJ",
                        "Macro_JPY",
                    ]
                    if c in full_train.columns
                ]
            
                if cols:
                    logger.info(
                        "イベント・マクロ特徴量統計\n%s",
                        full_train[cols].describe().to_string()
                    )
            # ★ここまで追加
           
            logger.info(f"AIモデルの学習を開始します (データ件数: {len(X)})...")
            base_model = RandomForestClassifier(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=3,
                min_samples_split=10,
                max_features="sqrt",
                bootstrap=True,
                n_jobs=2,
                random_state=42,
                class_weight="balanced_subsample"
            )
            
            # ===== 日付単位・10営業日ギャップ付き検証 =====

            def make_purged_date_splits(index, n_splits=2, gap=10):
                dates = pd.DatetimeIndex(
                    pd.to_datetime(index)
                ).normalize()

                unique_dates = pd.Index(
                    dates.unique()
                ).sort_values()

                # データ日数に合わせて検証期間を自動調整
                test_size = (
                    len(unique_dates) - gap * n_splits
                ) // (n_splits + 1)

                if (
                    test_size < 1
                    or len(unique_dates) - gap * n_splits
                    <= test_size * n_splits
                ):
                    raise ValueError(
                        f"時系列検証に必要な日数が不足しています。"
                        f"日数={len(unique_dates)}, "
                        f"分割数={n_splits}, "
                        f"間隔={gap}"
                    )

                splitter = TimeSeriesSplit(
                    n_splits=n_splits,
                    gap=gap,
                    test_size=test_size
                )

                # データ日数に合わせて検証期間を自動調整
                test_size = (
                    len(unique_dates) - gap * n_splits
                ) // (n_splits + 1)

                if (
                    test_size < 1
                    or len(unique_dates) - gap * n_splits
                    <= test_size * n_splits
                ):
                    raise ValueError(
                        f"時系列検証に必要な日数が不足しています。"
                        f"日数={len(unique_dates)}, "
                        f"分割数={n_splits}, "
                        f"間隔={gap}"
                    )

                splitter = TimeSeriesSplit(
                    n_splits=n_splits,
                    gap=gap,
                    test_size=test_size
                )

                splits = []

                for train_date_idx, valid_date_idx in splitter.split(unique_dates):
                    train_dates = unique_dates[train_date_idx]
                    valid_dates = unique_dates[valid_date_idx]

                    train_rows = np.flatnonzero(
                        dates.isin(train_dates)
                    )
                    valid_rows = np.flatnonzero(
                        dates.isin(valid_dates)
                    )

                    splits.append((train_rows, valid_rows))

                return splits

            # 日付単位で最後の20%を検証用にする
            all_dates = pd.DatetimeIndex(
                pd.to_datetime(X.index)
            ).normalize()

            unique_dates = pd.Index(
                all_dates.unique()
            ).sort_values()

            split_date_idx = int(len(unique_dates) * 0.8)

            # 検証開始前の10営業日は学習から除外
            train_dates = unique_dates[:split_date_idx - 10]
            valid_dates = unique_dates[split_date_idx:]

            train_mask = all_dates.isin(train_dates)
            valid_mask = all_dates.isin(valid_dates)

            X_train = X.iloc[np.flatnonzero(train_mask)]
            y_train = y.iloc[np.flatnonzero(train_mask)]

            X_valid = X.iloc[np.flatnonzero(valid_mask)]
            y_valid = y.iloc[np.flatnonzero(valid_mask)]

            logger.info(
                f"【日付分割】"
                f"学習期間={train_dates.min().date()}～{train_dates.max().date()}, "
                f"検証期間={valid_dates.min().date()}～{valid_dates.max().date()}, "
                f"間隔=10営業日"
            )

            # 学習データ内の確率校正も10営業日空ける
            validation_cv = make_purged_date_splits(
                X_train.index,
                n_splits=2,
                gap=10
            )

            validation_model = CalibratedClassifierCV(
                estimator=base_model,
                method="sigmoid",
                cv=validation_cv
            )

            validation_model.fit(X_train, y_train)

            valid_proba = validation_model.predict_proba(X_valid)[:, 1]
            
            # ===== 10営業日後損益率の回帰モデル検証 =====
            y_return_train = y_return.iloc[np.flatnonzero(train_mask)]
            
            validation_return_model = RandomForestRegressor(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=3,
                min_samples_split=10,
                max_features="sqrt",
                bootstrap=True,
                n_jobs=2,
                random_state=42
            )
            
            validation_return_model.fit(X_train, y_return_train)
            valid_return_pred = validation_return_model.predict(X_valid)

            # ===== AI予測順位別・実績検証 =====

            validation_meta = full_train.iloc[
                np.flatnonzero(valid_mask)
            ][
                [
                    "Symbol",
                    "Target",
                    "MACD_MaxGain_5D",
                    "MACD_MaxGain_10D",
                    "Future_Close_Gain_5D",
                    "Future_Close_Gain_10D",
                    "Future_MaxDrawdown_5D",
                    "Future_MaxDrawdown_10D",
                    "Stop_Return_5D",
                    "Stop_Return_10D",
                    "Stop_Hit_5D",
                    "Stop_Hit_10D",
                    "NextOpenGap",
                    "Close",
                    "SMA25",
                    "SMA75",
                    "BB_STD",
                    "Slope10",
                    "Slope20",
                    "SlopeAccel",
                    "VolRatio",
                    "VolVCP",
                    "Bias25",
                    "atr_ratio",
                    "Stage2_Score",
                    "RS20",
                    "RSI",
                    "ret1",
                    "ret5",
                    "MACD_Hist"
                ]
            ].copy()

            validation_meta["Date"] = pd.to_datetime(
                X_valid.index
            ).normalize()

            # 異常な10日リターンを出した銘柄を特定
            extreme_returns = validation_meta.loc[
                validation_meta["Future_Close_Gain_10D"].abs() > 1.0,
                [
                    "Symbol",
                    "Date",
                    "Future_Close_Gain_10D",
                    "NextOpenGap",
                    "Close"
                ]
            ].sort_values(
                "Future_Close_Gain_10D",
                key=lambda x: x.abs(),
                ascending=False
            ).head(20)

            if not extreme_returns.empty:
                logger.warning(
                    "【異常リターン上位20件】\n"
                    + extreme_returns.to_string(index=False)
                )
            else:
                logger.info(
                    "【異常リターン】100%超の銘柄はありません。"
                )
            
            validation_meta["Predicted_Probability"] = valid_proba
            validation_meta["Predicted_Return_10D"] = valid_return_pred

            # 日経平均の75日移動平均線で過去の地合いを分類
            n225 = yf.download(
                "^N225",
                period="3y",
                progress=False
            )

            if n225.empty:
                raise ValueError("過去の日経平均データを取得できません")

            n225_close = n225["Close"]

            if isinstance(n225_close, pd.DataFrame):
                n225_close = n225_close.iloc[:, 0]

            n225_dates = pd.to_datetime(
                n225.index
            ).tz_localize(None).normalize()

            n225_sma75 = n225_close.rolling(75).mean()

            n225_regime = pd.DataFrame({
                "Date": n225_dates,
                "N225_Above_SMA75": (
                    n225_close.to_numpy()
                    > n225_sma75.to_numpy()
                ),
                "N225_SMA75_Rising": (
                    n225_sma75.to_numpy()
                    > n225_sma75.shift(10).to_numpy()
                )
            })
            validation_meta = validation_meta.merge(
                n225_regime,
                on="Date",
                how="left"
            )

            if validation_meta["N225_Above_SMA75"].isna().any():
                raise ValueError(
                    "日経平均の地合いを判定できない検証日があります"
                )

            # ===== 本番と同じ銘柄選定を過去データに再現 =====

            validation_meta["SlopeScore"] = (
                validation_meta["Slope10"].clip(-0.01, 0.01) * 100
            )

            validation_meta["RiskWidth"] = (
                validation_meta["atr_ratio"] * Config.RISK_ATR_MULT
            ).clip(lower=Config.RISK_WIDTH_MIN)

            bias_bonus = (
                validation_meta["Bias25"]
                .clip(
                    Config.REWARD_BIAS_MIN,
                    Config.REWARD_BIAS_MAX
                )
                .abs()
                * Config.REWARD_BIAS_WEIGHT
            )

            slope_bonus = (
                validation_meta["SlopeScore"]
                .clip(
                    Config.SLOPE_SCORE_MIN,
                    Config.SLOPE_SCORE_MAX
                )
                * Config.REWARD_SLOPE_WEIGHT
            )

            validation_meta["RewardTarget"] = (
                Config.REWARD_BASE
                + validation_meta["Predicted_Probability"]
                * Config.REWARD_PROB_WEIGHT
                + bias_bonus
                + slope_bonus
                + validation_meta["Stage2_Score"]
                * Config.REWARD_STAGE2_WEIGHT
                + (
                    validation_meta["RS20"] - Config.RS20_BASE
                ).clip(
                    Config.RS20_MIN,
                    Config.RS20_MAX
                ) * Config.REWARD_RS20_WEIGHT
            ).clip(
                lower=Config.REWARD_MIN,
                upper=Config.REWARD_MAX
            )

            validation_meta["EV_Raw"] = (
                validation_meta["Predicted_Probability"]
                * validation_meta["RewardTarget"]
                - (
                    1.0 - validation_meta["Predicted_Probability"]
                ) * validation_meta["RiskWidth"]
            )

            validation_meta["VolExpansionScore"] = (
                Config.VOL_EXPANSION_PEAK
                - (
                    validation_meta["VolRatio"]
                    - Config.VOL_EXPANSION_CENTER
                ).abs()
            ).clip(
                Config.VOL_EXPANSION_MIN,
                Config.VOL_EXPANSION_PEAK
            )

            validation_meta["AccelBonus"] = np.where(
                validation_meta["SlopeAccel"] > 0,
                Config.ACCEL_BONUS_POSITIVE,
                np.where(
                    validation_meta["Predicted_Probability"]
                    < Config.HIGH_PROB_RELAX,
                    Config.ACCEL_BONUS_NEGATIVE,
                    Config.ACCEL_BONUS_NORMAL
                )
            )

            validation_meta["SustainabilityBonus"] = (
                1.0
                + validation_meta["Stage2_Score"]
                * Config.SUSTAINABILITY_STAGE2_WEIGHT
            )

            validation_meta["EV"] = (
                validation_meta["EV_Raw"]
                * validation_meta["VolExpansionScore"]
                * validation_meta["AccelBonus"]
                * validation_meta["SustainabilityBonus"]
            )

            validation_meta["SellScore"] = (
                (
                    (validation_meta["RSI"] > Config.SELL_RSI_HIGH)
                    & (validation_meta["ret1"] < Config.SELL_RET1_RSI)
                ).astype(int)
                + (
                    (
                        validation_meta["MACD_Hist"]
                        < -validation_meta["BB_STD"]
                        * Config.SELL_MACD_BB_MULT
                    )
                    & (
                        validation_meta["Slope20"]
                        < Config.SELL_MACD_SLOPE20
                    )
                ).astype(int)
                + (
                    (
                        validation_meta["Close"]
                        < validation_meta["SMA25"]
                        * Config.SELL_SMA25_BREAK
                    )
                    & (
                        validation_meta["ret1"]
                        < Config.SELL_RET1_SMA
                    )
                ).astype(int)
                + (
                    validation_meta["ret1"]
                    < Config.SELL_RET1_DROP
                ).astype(int)
            )

            validation_meta["CondSell"] = (
                validation_meta["SellScore"]
                >= Config.SELL_SCORE_THRESHOLD
            )

            validation_meta["IsSellSignal"] = (
                validation_meta["CondSell"]
                & (
                    validation_meta["Slope10"]
                    < Config.SELL_SLOPE10_MAX
                )
            )

            live_selected_days = []
            return_selected_days = []

            for date, day_data in validation_meta.groupby("Date"):

                max_prob = day_data["Predicted_Probability"].max()

                base_threshold = (
                    Config.THRESHOLD_NORMAL
                    if day_data["N225_Above_SMA75"].iloc[0]
                    else Config.THRESHOLD_STRICT
                )

                adjusted_threshold = (
                    min(
                        base_threshold,
                        max_prob * Config.DYNAMIC_THRESHOLD_RATIO
                    )
                    if max_prob > Config.DYNAMIC_THRESHOLD_TRIGGER
                    else base_threshold
                )

                cond_tech = (
                    (day_data["VolRatio"] > Config.TECH_VOLRATIO_MIN)
                    & (day_data["VolVCP"] < Config.TECH_VOLVCP_MAX)
                    & day_data["Bias25"].between(
                        Config.TECH_BIAS25_MIN,
                        Config.TECH_BIAS25_MAX
                    )
                    & day_data["ret5"].between(
                        Config.PRECURSOR_RET5_MIN,
                        Config.PRECURSOR_RET5_MAX
                    )
                    & (day_data["Slope20"] > Config.SETUP_SLOPE20_MIN)
                    & (
                        day_data["SMA25"]
                        <= day_data["SMA75"] * Config.SETUP_SMA75_RATIO
                    )
                )

                if max_prob > Config.HIGH_PROB_RELAX:
                    cond_slope = (
                        day_data["Slope20"] > Config.SLOPE20_RELAXED
                    )
                else:
                    cond_slope = (
                        day_data["Slope20"] > Config.SLOPE20_MIN
                    )

                cond_prob = (
                    day_data["Predicted_Probability"]
                    >= adjusted_threshold
                )

                strict_pool = day_data[
                    cond_prob
                    & cond_tech
                    & cond_slope
                    & ~day_data["CondSell"]
                    & (day_data["EV"] > Config.EV_MIN)
                ].copy()

                if not strict_pool.empty:
                    ev_candidates = strict_pool.sort_values(
                        "EV",
                        ascending=False
                    ).head(Config.POTENTIAL_TOP_N).copy()

                    return_candidates = strict_pool.sort_values(
                        "Predicted_Return_10D",
                        ascending=False
                    ).head(Config.POTENTIAL_TOP_N).copy()

                    ev_candidates["SelectionRoute"] = "厳選候補"
                    return_candidates["SelectionRoute"] = "回帰順位・厳選候補"

                    live_selected_days.append(ev_candidates)
                    return_selected_days.append(return_candidates)

                else:
                    potential_pool = day_data[
                        (~day_data["IsSellSignal"])
                        & cond_tech
                    ].copy()

                    if not potential_pool.empty:
                        ev_candidates = potential_pool.sort_values(
                            "Predicted_Probability",
                            ascending=False
                        ).head(Config.POTENTIAL_TOP_N).copy()

                        return_candidates = potential_pool.sort_values(
                            "Predicted_Return_10D",
                            ascending=False
                        ).head(Config.POTENTIAL_TOP_N).copy()

                        ev_candidates["SelectionRoute"] = "救済候補"
                        return_candidates["SelectionRoute"] = "回帰順位・救済候補"

                        live_selected_days.append(ev_candidates)
                        return_selected_days.append(return_candidates)

            if live_selected_days:
                live_selected_meta = pd.concat(
                    live_selected_days,
                    ignore_index=True
                )
            else:
                live_selected_meta = pd.DataFrame()

            if return_selected_days:
                return_selected_meta = pd.concat(
                    return_selected_days,
                    ignore_index=True
                )
            else:
                return_selected_meta = pd.DataFrame()

            logger.info(
                f"【本番選定再現】"
                f"選定銘柄数={len(live_selected_meta):,} "
                f"厳選候補={int((live_selected_meta['SelectionRoute'] == '厳選候補').sum()) if not live_selected_meta.empty else 0:,} "
                f"救済候補={int((live_selected_meta['SelectionRoute'] == '救済候補').sum()) if not live_selected_meta.empty else 0:,}"
            )

            # ===== 本番選定再現ここまで =====
            
            daily_agg = {
                "候補数": ("Symbol", "size"),
                "Target成功率": ("Target", "mean"),
                "5日最大上昇率": ("MACD_MaxGain_5D", "mean"),
                "10日最大上昇率": ("MACD_MaxGain_10D", "mean"),
                "5日終値リターン": ("Future_Close_Gain_5D", "mean"),
                "10日終値リターン": ("Future_Close_Gain_10D", "mean"),
                "5日最大下落率": ("Future_MaxDrawdown_5D", "mean"),
                "10日最大下落率": ("Future_MaxDrawdown_10D", "mean")
            }

            # ===== 従来順位と回帰モデル順位の比較 =====
            for label, selected_data in [
                ("従来順位", live_selected_meta),
                ("回帰モデル順位", return_selected_meta)
            ]:
                if selected_data.empty:
                    logger.info(
                        f"【順位比較・{label}】選定銘柄なし"
                    )
                    continue

                selected_daily = selected_data.groupby(
                    "Date"
                ).agg(**daily_agg)

                selected_avg = selected_daily.mean()

                logger.info(
                    f"【順位比較・{label}】"
                    f"検証日数={len(selected_daily):,} "
                    f"1日平均候補={selected_avg['候補数']:.1f} "
                    f"Target成功率={selected_avg['Target成功率']:.2%} "
                    f"5日終値リターン={selected_avg['5日終値リターン']:.2%} "
                    f"10日終値リターン={selected_avg['10日終値リターン']:.2%} "
                    f"10日最大下落率={selected_avg['10日最大下落率']:.2%}"
                )
            # ===== 順位比較ここまで =====
            
            # 全候補の日別平均
            baseline_daily = validation_meta.groupby(
                "Date"
            ).agg(**daily_agg)

            baseline_avg = baseline_daily.mean()

            logger.info(
                f"【AI順位検証・全候補】"
                f"検証日数={len(baseline_daily):,} "
                f"1日平均候補={baseline_avg['候補数']:.1f} "
                f"Target成功率={baseline_avg['Target成功率']:.2%} "
                f"5日最大上昇={baseline_avg['5日最大上昇率']:.2%} "
                f"10日最大上昇={baseline_avg['10日最大上昇率']:.2%} "
                f"5日終値={baseline_avg['5日終値リターン']:.2%} "
                f"10日終値={baseline_avg['10日終値リターン']:.2%} "
                f"5日最大下落={baseline_avg['5日最大下落率']:.2%} "
                f"10日最大下落={baseline_avg['10日最大下落率']:.2%}"
            )

            # 日別の予測確率上位10銘柄・上位20銘柄
            ranked_meta = validation_meta.sort_values(
                ["Date", "Predicted_Probability"],
                ascending=[True, False]
            )

            for top_n in [10, 20]:
                top_data = ranked_meta.groupby(
                    "Date",
                    sort=False
                ).head(top_n)

                top_daily = top_data.groupby(
                    "Date"
                ).agg(**daily_agg)

                top_avg = top_daily.mean()

                logger.info(
                    f"【AI順位検証・日別上位{top_n}銘柄】"
                    f"検証日数={len(top_daily):,} "
                    f"1日平均候補={top_avg['候補数']:.1f} "
                    f"Target成功率={top_avg['Target成功率']:.2%} "
                    f"5日最大上昇={top_avg['5日最大上昇率']:.2%} "
                    f"10日最大上昇={top_avg['10日最大上昇率']:.2%} "
                    f"5日終値={top_avg['5日終値リターン']:.2%} "
                    f"10日終値={top_avg['10日終値リターン']:.2%} "
                    f"5日最大下落={top_avg['5日最大下落率']:.2%} "
                    f"10日最大下落={top_avg['10日最大下落率']:.2%}"
                )

            # ===== ATR損切りを考慮した実売買想定 =====

            trade_daily_agg = {
                "5日平均損益": ("Stop_Return_5D", "mean"),
                "5日勝率": (
                    "Stop_Return_5D",
                    lambda x: (x > 0).mean()
                ),
                "5日損切率": ("Stop_Hit_5D", "mean"),
                "10日平均損益": ("Stop_Return_10D", "mean"),
                "10日勝率": (
                    "Stop_Return_10D",
                    lambda x: (x > 0).mean()
                ),
                "10日損切率": ("Stop_Hit_10D", "mean")
            }

            def log_trade_result(label, data):
                trade_daily = data.groupby(
                    "Date"
                ).agg(**trade_daily_agg)

                trade_avg = trade_daily.mean()

                logger.info(
                    f"【実売買想定・{label}】"
                    f"検証日数={len(trade_daily):,} "
                    f"5日平均損益={trade_avg['5日平均損益']:.2%} "
                    f"5日勝率={trade_avg['5日勝率']:.2%} "
                    f"5日損切率={trade_avg['5日損切率']:.2%} "
                    f"10日平均損益={trade_avg['10日平均損益']:.2%} "
                    f"10日勝率={trade_avg['10日勝率']:.2%} "
                    f"10日損切率={trade_avg['10日損切率']:.2%}"
                )

                if "期間" in label:
                    return

                # 期間を時系列順に3分割して安定性を確認
                period_indices = np.array_split(
                    np.arange(len(trade_daily)), 3
                )

                for period_no, indices in enumerate(period_indices, 1):
                    period_data = trade_daily.iloc[indices]

                    if period_data.empty:
                        continue

                    period_avg = period_data.mean()

                    logger.info(
                        f"【実売買想定・{label}・期間{period_no}】"
                        f"日数={len(period_data)} "
                        f"開始={period_data.index.min():%Y-%m-%d} "
                        f"終了={period_data.index.max():%Y-%m-%d} "
                        f"5日平均損益={period_avg['5日平均損益']:.2%} "
                        f"5日勝率={period_avg['5日勝率']:.2%} "
                        f"10日平均損益={period_avg['10日平均損益']:.2%} "
                        f"10日勝率={period_avg['10日勝率']:.2%} "
                        f"10日損切率={period_avg['10日損切率']:.2%}"
                    )

            # ===== 本番条件通過銘柄・選定順位の比較 =====

            strict_ev_top5_days = []
            strict_prob_top5_days = []
            bull_prob_top5_days = []

            for date, day_data in validation_meta.groupby("Date"):

                max_prob = day_data["Predicted_Probability"].max()

                base_threshold = (
                    Config.THRESHOLD_NORMAL
                    if day_data["N225_Above_SMA75"].iloc[0]
                    else Config.THRESHOLD_STRICT
                )

                adjusted_threshold = (
                    min(
                        base_threshold,
                        max_prob * Config.DYNAMIC_THRESHOLD_RATIO
                    )
                    if max_prob > Config.DYNAMIC_THRESHOLD_TRIGGER
                    else base_threshold
                )

                cond_tech = (
                    (day_data["VolRatio"] > Config.TECH_VOLRATIO_MIN)
                    & (day_data["VolVCP"] < Config.TECH_VOLVCP_MAX)
                    & day_data["Bias25"].between(
                        Config.TECH_BIAS25_MIN,
                        Config.TECH_BIAS25_MAX
                    )
                    & day_data["ret5"].between(
                        Config.PRECURSOR_RET5_MIN,
                        Config.PRECURSOR_RET5_MAX
                    )
                    & (day_data["Slope20"] > Config.SETUP_SLOPE20_MIN)
                    & (
                        day_data["SMA25"]
                        <= day_data["SMA75"] * Config.SETUP_SMA75_RATIO
                    )
                )

                cond_slope = (
                    day_data["Slope20"] > (
                        Config.SLOPE20_RELAXED
                        if max_prob > Config.HIGH_PROB_RELAX
                        else Config.SLOPE20_MIN
                    )
                )

                eligible = day_data[
                    (day_data["Predicted_Probability"] >= adjusted_threshold)
                    & cond_tech
                    & cond_slope
                    & ~day_data["CondSell"]
                    & (day_data["EV"] > Config.EV_MIN)
                ].copy()

                if eligible.empty:
                    continue

                ev_top5 = eligible.sort_values(
                    "EV",
                    ascending=False
                ).head(5)

                prob_top5 = eligible.sort_values(
                    "Predicted_Probability",
                    ascending=False
                ).head(5)

                strict_ev_top5_days.append(ev_top5)
                strict_prob_top5_days.append(prob_top5)

                if bool(day_data["N225_Above_SMA75"].iloc[0]):
                    bull_prob_top5_days.append(prob_top5)

            if strict_ev_top5_days:
                strict_ev_top5 = pd.concat(
                    strict_ev_top5_days,
                    ignore_index=True
                )
                log_trade_result(
                    "本番条件通過・EV順上位5",
                    strict_ev_top5
                )

            if strict_prob_top5_days:
                strict_prob_top5 = pd.concat(
                    strict_prob_top5_days,
                    ignore_index=True
                )
                log_trade_result(
                    "本番条件通過・AI確率順上位5",
                    strict_prob_top5
                )

            if bull_prob_top5_days:
                bull_prob_top5 = pd.concat(
                    bull_prob_top5_days,
                    ignore_index=True
                )

                all_dates = pd.Index(
                    sorted(validation_meta["Date"].unique()),
                    name="Date"
                )

                no_trade_daily = bull_prob_top5.groupby(
                    "Date"
                ).agg(**trade_daily_agg).reindex(
                    all_dates,
                    fill_value=0
                )

                no_trade_avg = no_trade_daily.mean()

                bear_days = (
                    validation_meta.groupby("Date")[
                        "N225_Above_SMA75"
                    ].first() == False
                ).sum()

                logger.info(
                    "【実売買想定・強気相場のみAI確率順上位5】"
                    f"検証日数={len(no_trade_daily)} "
                    f"弱気相場取引停止日数={bear_days} "
                    f"5日平均損益={no_trade_avg['5日平均損益']:.2%} "
                    f"5日勝率={no_trade_avg['5日勝率']:.2%} "
                    f"5日損切率={no_trade_avg['5日損切率']:.2%} "
                    f"10日平均損益={no_trade_avg['10日平均損益']:.2%} "
                    f"10日勝率={no_trade_avg['10日勝率']:.2%} "
                    f"10日損切率={no_trade_avg['10日損切率']:.2%}"
                )

            # 強気相場のみAI確率順上位5の期間別成績
                period_indices = np.array_split(
                    np.arange(len(no_trade_daily)), 3
                )

                for period_no, indices in enumerate(period_indices, 1):
                    period_data = no_trade_daily.iloc[indices]

                    if period_data.empty:
                        continue

                    period_avg = period_data.mean()

                    logger.info(
                        f"【強気相場のみAI確率順上位5・期間{period_no}】"
                        f"日数={len(period_data)} "
                        f"開始={period_data.index.min():%Y-%m-%d} "
                        f"終了={period_data.index.max():%Y-%m-%d} "
                        f"5日平均損益={period_avg['5日平均損益']:.2%} "
                        f"10日平均損益={period_avg['10日平均損益']:.2%}"
                    )
            
            # ===== 本番条件通過銘柄・選定順位の比較ここまで =====
            
            # 本番と同じ条件で選定した銘柄の実売買成績
            if not live_selected_meta.empty:
                log_trade_result(
                    "本番選定銘柄",
                    live_selected_meta
                )
            else:
                logger.info(
                    "【実売買想定・本番選定銘柄】該当銘柄なし"
                )

            # 本番選定銘柄の翌営業日ギャップ別に実売買成績を比較
            if not live_selected_meta.empty:
                gap_data = live_selected_meta.dropna(
                    subset=["NextOpenGap"]
                ).copy()

                if len(gap_data) >= 4:
                    gap_data["_GapRank"] = gap_data[
                        "NextOpenGap"
                    ].rank(method="first", pct=True)

                    gap_data["_GapGroup"] = pd.cut(
                        gap_data["_GapRank"],
                        bins=[0, 0.25, 0.50, 0.75, 1.0],
                        labels=["Q1低ギャップ", "Q2", "Q3", "Q4高ギャップ"],
                        include_lowest=True
                    )

                    for gap_group in [
                        "Q1低ギャップ",
                        "Q2",
                        "Q3",
                        "Q4高ギャップ"
                    ]:
                        group_data = gap_data[
                            gap_data["_GapGroup"] == gap_group
                        ].copy()

                        if not group_data.empty:
                            logger.info(
                                f"【寄り付きギャップ別・{gap_group}】"
                                f"銘柄数={len(group_data)} "
                                f"平均ギャップ={group_data['NextOpenGap'].mean():.2%}"
                            )

                            log_trade_result(
                                f"本番選定銘柄・{gap_group}",
                                group_data
                            )
            
            # 本番選定銘柄を日経平均の地合い別に比較
            if not live_selected_meta.empty:
                for above_sma75, regime_label in [
                    (True, "75日線より上"),
                    (False, "75日線以下")
                ]:
                    regime_selected = live_selected_meta[
                        live_selected_meta["N225_Above_SMA75"]
                        == above_sma75
                    ]

                    if not regime_selected.empty:
                        log_trade_result(
                            f"本番選定銘柄・{regime_label}",
                            regime_selected
                        )
                    else:
                        logger.info(
                            f"【実売買想定・本番選定銘柄・{regime_label}】"
                            "該当データなし"
                        )

            # 本番選定銘柄の売り警戒スコア別に実売買成績を比較
            if not live_selected_meta.empty:
                for sell_score in [0, 1]:
                    score_selected = live_selected_meta[
                        live_selected_meta["SellScore"] == sell_score
                    ]

                    if not score_selected.empty:
                        log_trade_result(
                            f"本番選定銘柄・SellScore={sell_score}",
                            score_selected
                        )
                    else:
                        logger.info(
                            f"【実売買想定・本番選定銘柄・SellScore={sell_score}】"
                            "該当データなし"
                        )
            
            # 本番選定銘柄の特徴量を期間別・上下25%別に比較
            if not live_selected_meta.empty:
                period_dates = sorted(
                    live_selected_meta["Date"].dropna().unique()
                )

                period_map = {}

                for period_no, date_group in enumerate(
                    np.array_split(period_dates, 3), 1
                ):
                    for date in date_group:
                        period_map[date] = period_no

                for feature_name in [
                    "Slope20",
                    "Bias25",
                    "VolRatio",
                    "Stage2_Score"
                ]:
                    feature_data = live_selected_meta.dropna(
                        subset=[feature_name]
                    ).copy()

                    feature_data["_Period"] = (
                        feature_data["Date"].map(period_map)
                    )

                    for period_no, period_data in feature_data.groupby(
                        "_Period"
                    ):
                        if len(period_data) < 8:
                            continue

                        period_data = period_data.copy()

                        period_data["_FeatureRank"] = (
                            period_data[feature_name].rank(
                                method="first",
                                pct=True
                            )
                        )

                        for rank_label, rank_condition in [
                            (
                                "下位25%",
                                period_data["_FeatureRank"] <= 0.25
                            ),
                            (
                                "上位25%",
                                period_data["_FeatureRank"] >= 0.75
                            )
                        ]:
                            rank_data = period_data[
                                rank_condition
                            ]

                            if not rank_data.empty:
                                log_trade_result(
                                    f"本番選定銘柄・期間{period_no}・"
                                    f"{feature_name}・{rank_label}",
                                    rank_data
                                )

            # 本番選定銘柄の勝ち組・負け組で選定時特徴量を比較
            if not live_selected_meta.empty:
                compare_features = [
                    "Slope20",
                    "Bias25",
                    "VolRatio",
                    "Stage2_Score",
                    "RS20",
                    "ret5",
                    "MACD_Hist"
                ]

                for horizon in ["5D", "10D"]:
                    return_col = f"Stop_Return_{horizon}"

                    result_data = live_selected_meta.dropna(
                        subset=[return_col]
                    ).copy()

                    winners = result_data[
                        result_data[return_col] > 0
                    ]
                    losers = result_data[
                        result_data[return_col] < 0
                    ]

                    logger.info(
                        f"【本番選定銘柄・{horizon}日勝ち組負け組比較】"
                        f"勝ち銘柄数={len(winners)} "
                        f"負け銘柄数={len(losers)}"
                    )

                    if winners.empty or losers.empty:
                        continue

                    for feature in compare_features:
                        valid_winners = winners[feature].dropna()
                        valid_losers = losers[feature].dropna()

                        if valid_winners.empty or valid_losers.empty:
                            continue

                        winner_median = valid_winners.median()
                        loser_median = valid_losers.median()

                        logger.info(
                            f"【勝ち組負け組・{horizon}日・{feature}】"
                            f"勝ち組中央値={winner_median:.5f} "
                            f"負け組中央値={loser_median:.5f} "
                            f"差={winner_median - loser_median:+.5f}"
                        )
            
            # 直近期間で下位25%を除外した場合の実売買成績を比較
            if not live_selected_meta.empty:
                recent_data = live_selected_meta[
                    live_selected_meta["Date"].map(period_map) == 3
                ].dropna(
                    subset=["Slope20", "Bias25"]
                ).copy()

                if not recent_data.empty:
                    recent_data["_SlopeRank"] = recent_data[
                        "Slope20"
                    ].rank(method="first", pct=True)

                    recent_data["_BiasRank"] = recent_data[
                        "Bias25"
                    ].rank(method="first", pct=True)

                    log_trade_result(
                        "本番選定銘柄・期間3・除外なし",
                        recent_data
                    )

                    slope_excluded = recent_data[
                        recent_data["_SlopeRank"] > 0.25
                    ].copy()

                    bias_excluded = recent_data[
                        recent_data["_BiasRank"] > 0.25
                    ].copy()

                    both_excluded = recent_data[
                        (recent_data["_SlopeRank"] > 0.25)
                        & (recent_data["_BiasRank"] > 0.25)
                    ].copy()

                    log_trade_result(
                        "本番選定銘柄・期間3・Slope20下位25%除外",
                        slope_excluded
                    )

                    log_trade_result(
                        "本番選定銘柄・期間3・Bias25下位25%除外",
                        bias_excluded
                    )

                    log_trade_result(
                        "本番選定銘柄・期間3・両方下位25%除外",
                        both_excluded
                    )
            
            # 日ごとの全検証対象銘柄を基準に、特徴量を個別検証
            if not live_selected_meta.empty:
                daily_thresholds = validation_meta.groupby(
                    "Date"
                ).agg(
                    _Slope20_Q25=(
                        "Slope20",
                        lambda x: x.quantile(0.25)
                    ),
                    _Bias25_Q25=(
                        "Bias25",
                        lambda x: x.quantile(0.25)
                    ),
                    _Bias25_Q75=(
                        "Bias25",
                        lambda x: x.quantile(0.75)
                    ),
                    _VolRatio_Q75=(
                        "VolRatio",
                        lambda x: x.quantile(0.75)
                    ),
                    _ret5_Q75=(
                        "ret5",
                        lambda x: x.quantile(0.75)
                    ),
                    _MACD_Hist_Q25=(
                        "MACD_Hist",
                        lambda x: x.quantile(0.25)
                    )
                ).reset_index()

                feature_test_data = live_selected_meta.merge(
                    daily_thresholds,
                    on="Date",
                    how="inner"
                )

                filter_tests = [
                    (
                        "Bias25上位25%除外",
                        ["Bias25", "_Bias25_Q75"],
                        lambda d: d["Bias25"] <= d["_Bias25_Q75"]
                    ),
                    (
                        "VolRatio上位25%除外",
                        ["VolRatio", "_VolRatio_Q75"],
                        lambda d: d["VolRatio"] <= d["_VolRatio_Q75"]
                    ),
                    (
                        "ret5上位25%除外",
                        ["ret5", "_ret5_Q75"],
                        lambda d: d["ret5"] <= d["_ret5_Q75"]
                    ),
                    (
                        "MACD_Hist下位25%除外",
                        ["MACD_Hist", "_MACD_Hist_Q25"],
                        lambda d: d["MACD_Hist"] >= d["_MACD_Hist_Q25"]
                    )
                ]

                for test_name, required_columns, condition in filter_tests:
                    test_data = feature_test_data.dropna(
                        subset=required_columns
                    ).copy()

                    test_data = test_data[
                        condition(test_data)
                    ].copy()

                    logger.info(
                        f"【本番選定銘柄・{test_name}】"
                        f"選定銘柄数={len(test_data)} "
                        f"対象日数={test_data['Date'].nunique()}"
                    )

                    if not test_data.empty:
                        log_trade_result(
                            f"本番選定銘柄・{test_name}",
                            test_data
                        )

                combined_columns = [
                    "Bias25",
                    "_Bias25_Q75",
                    "VolRatio",
                    "_VolRatio_Q75",
                    "ret5",
                    "_ret5_Q75",
                    "MACD_Hist",
                    "_MACD_Hist_Q25"
                ]

                combined_test_data = feature_test_data.dropna(
                    subset=combined_columns
                ).copy()

                combined_test_data = combined_test_data[
                    (combined_test_data["Bias25"] <= combined_test_data["_Bias25_Q75"])
                    & (combined_test_data["VolRatio"] <= combined_test_data["_VolRatio_Q75"])
                    & (combined_test_data["ret5"] <= combined_test_data["_ret5_Q75"])
                    & (combined_test_data["MACD_Hist"] >= combined_test_data["_MACD_Hist_Q25"])
                ].copy()

                logger.info(
                    "【本番選定銘柄・4条件同時適用】"
                    f"選定銘柄数={len(combined_test_data)} "
                    f"対象日数={combined_test_data['Date'].nunique()}"
                )

                if not combined_test_data.empty:
                    log_trade_result(
                        "本番選定銘柄・4条件同時適用",
                        combined_test_data
                    )
                
                for feature_name, threshold_name in [
                    ("Slope20", "_Slope20_Q25"),
                    ("Bias25", "_Bias25_Q25")
                ]:
                    test_data = feature_test_data.dropna(
                        subset=[feature_name, threshold_name]
                    ).copy()

                    test_data = test_data[
                        test_data[feature_name] <= test_data[threshold_name]
                    ].copy()

                    logger.info(
                        f"【本番選定銘柄・{feature_name}単独下位25%】"
                        f"選定銘柄数={len(test_data)} "
                        f"対象日数={test_data['Date'].nunique()}"
                    )

                    if not test_data.empty:
                        log_trade_result(
                            f"本番選定銘柄・{feature_name}単独下位25%",
                            test_data
                        )

                        for _, row in test_data.iterrows():
                            logger.info(
                                f"【下位25%該当銘柄】"
                                f"検証項目={feature_name} "
                                f"選定日={str(row['Date'])[:10]} "
                                f"銘柄={row['Symbol']} "
                                f"選定経路={row['SelectionRoute']} "
                                f"AI確率={row['Predicted_Probability']:.2%} "
                                f"EV={row['EV']:.2%} "
                                f"Slope20={row['Slope20']:.2%} "
                                f"Bias25={row['Bias25']:.2%} "
                                f"5日損益={row['Stop_Return_5D']:.2%} "
                                f"10日損益={row['Stop_Return_10D']:.2%} "
                                f"5日損切={row['Stop_Hit_5D']} "
                                f"10日損切={row['Stop_Hit_10D']}"
                            )
            # Slope20とBias25の両方が日別下位25%の銘柄を検証
            if not live_selected_meta.empty:
                both_test_data = feature_test_data.dropna(
                    subset=[
                        "Slope20",
                        "_Slope20_Q25",
                        "Bias25",
                        "_Bias25_Q25"
                    ]
                ).copy()

                both_test_data = both_test_data[
                    (both_test_data["Slope20"] <= both_test_data["_Slope20_Q25"])
                    & (both_test_data["Bias25"] <= both_test_data["_Bias25_Q25"])
                ].copy()

                logger.info(
                    "【本番選定銘柄・Slope20とBias25同時下位25%】"
                    f"選定銘柄数={len(both_test_data)} "
                    f"対象日数={both_test_data['Date'].nunique()}"
                )

                if not both_test_data.empty:
                    log_trade_result(
                        "本番選定銘柄・Slope20とBias25同時下位25%",
                        both_test_data
                    )

                    for _, row in both_test_data.iterrows():
                        logger.info(
                            f"【両方下位25%該当銘柄】"
                            f"選定日={str(row['Date'])[:10]} "
                            f"銘柄={row['Symbol']} "
                            f"選定経路={row['SelectionRoute']} "
                            f"AI確率={row['Predicted_Probability']:.2%} "
                            f"EV={row['EV']:.2%} "
                            f"Slope20={row['Slope20']:.2%} "
                            f"Bias25={row['Bias25']:.2%} "
                            f"5日損益={row['Stop_Return_5D']:.2%} "
                            f"10日損益={row['Stop_Return_10D']:.2%} "
                            f"5日損切={row['Stop_Hit_5D']} "
                            f"10日損切={row['Stop_Hit_10D']}"
                        )
            # 日別下位25%を除外した残りの銘柄で実売買成績を比較
            if not live_selected_meta.empty:
                daily_comparison_base = feature_test_data.dropna(
                    subset=[
                        "Slope20",
                        "_Slope20_Q25",
                        "Bias25",
                        "_Bias25_Q25"
                    ]
                ).copy()

                comparison_sets = [
                    (
                        "除外なし",
                        daily_comparison_base
                    ),
                    (
                        "Slope20下位25%除外",
                        daily_comparison_base[
                            daily_comparison_base["Slope20"]
                            > daily_comparison_base["_Slope20_Q25"]
                        ].copy()
                    ),
                    (
                        "Bias25下位25%除外",
                        daily_comparison_base[
                            daily_comparison_base["Bias25"]
                            > daily_comparison_base["_Bias25_Q25"]
                        ].copy()
                    ),
                    (
                        "両方下位25%除外",
                        daily_comparison_base[
                            (daily_comparison_base["Slope20"]
                             > daily_comparison_base["_Slope20_Q25"])
                            & (daily_comparison_base["Bias25"]
                               > daily_comparison_base["_Bias25_Q25"])
                        ].copy()
                    )
                ]

                for comparison_label, comparison_data in comparison_sets:
                    logger.info(
                        f"【日別除外比較・{comparison_label}】"
                        f"選定銘柄数={len(comparison_data)} "
                        f"対象日数={comparison_data['Date'].nunique()}"
                    )

                    if not comparison_data.empty:
                        log_trade_result(
                            f"日別除外比較・{comparison_label}",
                            comparison_data
                        )
            
            log_trade_result("全候補", validation_meta)

            for top_n in [5, 10, 20]:
                trade_top = ranked_meta.groupby(
                    "Date",
                    sort=False
                ).head(top_n)

                log_trade_result(
                    f"日別上位{top_n}銘柄",
                    trade_top
                )

            # ===== 日経平均の地合い別・上位銘柄の実売買検証 =====

            for top_n in [5, 10, 20]:

                top_trade = ranked_meta.groupby(
                    "Date",
                    sort=False
                ).head(top_n)

                for above_sma75, regime_label in [
                    (True, "75日線より上"),
                    (False, "75日線以下")
                ]:
                    regime_data = top_trade[
                        top_trade["N225_Above_SMA75"] == above_sma75
                    ]

                    if regime_data.empty:
                        logger.info(
                            f"【地合い別実売買・上位{top_n}銘柄・{regime_label}】"
                            "該当データなし"
                        )
                        continue

                    regime_daily = regime_data.groupby(
                        "Date"
                    ).agg(**trade_daily_agg)

                    regime_avg = regime_daily.mean()

                    logger.info(
                        f"【地合い別実売買・上位{top_n}銘柄・{regime_label}】"
                        f"検証日数={len(regime_daily)} "
                        f"平均候補数={len(regime_data) / len(regime_daily):.1f} "
                        f"5日平均損益={regime_avg['5日平均損益']:.2%} "
                        f"5日勝率={regime_avg['5日勝率']:.2%} "
                        f"5日損切率={regime_avg['5日損切率']:.2%} "
                        f"10日平均損益={regime_avg['10日平均損益']:.2%} "
                        f"10日勝率={regime_avg['10日勝率']:.2%} "
                        f"10日損切率={regime_avg['10日損切率']:.2%}"
                    )

                    # 地合い別の検証期間を時系列順に3分割
                    period_indices = np.array_split(
                        np.arange(len(regime_daily)), 3
                    )

                    for period_no, indices in enumerate(period_indices, 1):
                        period_data = regime_daily.iloc[indices]

                        if period_data.empty:
                            continue

                        period_avg = period_data.mean()

                        logger.info(
                            f"【地合い別実売買・上位{top_n}銘柄・{regime_label}"
                            f"・期間{period_no}】"
                            f"日数={len(period_data)} "
                            f"開始={period_data.index.min():%Y-%m-%d} "
                            f"終了={period_data.index.max():%Y-%m-%d} "
                            f"5日平均損益={period_avg['5日平均損益']:.2%} "
                            f"5日勝率={period_avg['5日勝率']:.2%} "
                            f"5日損切率={period_avg['5日損切率']:.2%} "
                            f"10日平均損益={period_avg['10日平均損益']:.2%} "
                            f"10日勝率={period_avg['10日勝率']:.2%} "
                            f"10日損切率={period_avg['10日損切率']:.2%}"
                        )

            # ===== 地合い別実売買検証ここまで =====
            
            # ===== 実売買想定ここまで =====
            
            # ===== AI予測順位別・実績検証ここまで =====

            # ROC-AUC
            if y_valid.nunique() >= 2:
                valid_auc = roc_auc_score(y_valid, valid_proba)
            else:
                valid_auc = float("nan")

            # Brier Score
            valid_brier = brier_score_loss(y_valid, valid_proba)

            logger.info(
                f"【未見データ検証】"
                f"件数={len(X_valid):,}, "
                f"Target=1={int(y_valid.sum()):,}, "
                f"ROC-AUC={valid_auc:.3f}, "
                f"Brier={valid_brier:.4f}"
            )

            # 確率帯ごとの実績Target=1率
            for prob_threshold in [0.35, 0.40, 0.50, 0.70]:
                mask = valid_proba >= prob_threshold
                count = int(mask.sum())

                if count > 0:
                    success_rate = y_valid.to_numpy()[mask].mean()

                    logger.info(
                        f"【未見データ検証】"
                        f"確率{prob_threshold:.2f}以上: "
                        f"{count:,}件, "
                        f"実績Target=1率={success_rate:.1%}"
                    )
                else:
                    logger.info(
                        f"【未見データ検証】"
                        f"確率{prob_threshold:.2f}以上: 0件"
                    )

            # ===== 未見データ検証ここまで =====

            # 手動検証のみの場合は、ここで終了
            # 本番モデルの再学習・保存は行わない
            if diagnostics_only:
                logger.info(
                    "手動検証が完了しました。既存モデルは変更していません。"
                )
                return True

            # 本番モデルも10営業日ギャップ付きで確率校正
            final_cv = make_purged_date_splits(
                X.index,
                n_splits=3,
                gap=10
            )

            self.model = CalibratedClassifierCV(
                estimator=base_model,
                method="sigmoid",
                cv=final_cv
            )

            self.model.fit(X, y)

            # ===== 本番用・10営業日後リターン回帰モデル =====
            return_mask = y_return.notna()

            X_return = X.loc[return_mask]
            y_return_train = y_return.loc[return_mask]

            if X_return.empty:
                logger.error(
                    "回帰モデルの学習に使える10営業日後リターンがありません。"
                )
                return False

            self.return_model = RandomForestRegressor(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=3,
                min_samples_split=10,
                max_features="sqrt",
                bootstrap=True,
                n_jobs=-1,
                random_state=42
            )

            self.return_model.fit(
                X_return,
                y_return_train
            )

            joblib.dump(
                self.return_model,
                Config.RETURN_MODEL_PATH
            )

            logger.info(
                "本番用回帰モデルを学習・保存しました。"
                f"学習件数={len(X_return):,}"
            )
            # ===== 回帰モデル学習ここまで =====
            
            # ★ここから追加
            
            rf = self.model.calibrated_classifiers_[0].estimator
            
            importance = (
                pd.Series(
                    rf.feature_importances_,
                    index=self.factory.FEATURE_COLS
                )
                .sort_values(ascending=False)
            )
            
            if Config.DEBUG_FEATURE_LOG:
                logger.info(
                    "特徴量重要度（全特徴量）\n%s",
                    importance.to_string()
                )

            # ===== 特徴量グループ別重要度 =====
            if Config.DEBUG_FEATURE_LOG:
            
                feature_group_importance = {
                    "TECHNICAL": importance[
                        importance.index.isin(self.factory.TECHNICAL_FEATURES)
                    ].sum(),
            
                    "VOLUME": importance[
                        importance.index.isin(self.factory.VOLUME_FEATURES)
                    ].sum(),
            
                    "EVENT": importance[
                        importance.index.isin(self.factory.EVENT_FEATURES)
                    ].sum(),
            
                    "MACRO": importance[
                        importance.index.isin(self.factory.MACRO_FEATURES)
                    ].sum(),
                }
            
                group_df = (
                    pd.Series(feature_group_importance)
                    .sort_values(ascending=False)
                )
            
                logger.info(
                    "特徴量グループ別重要度\n%s",
                    group_df.to_string()
                )
            
            train_proba = self.model.predict_proba(X)[:, 1]
            
            logger.info(
                f"学習データ確率: "
                f"max={train_proba.max():.3f}, "
                f"95%={np.percentile(train_proba, 95):.3f}, "
                f"99%={np.percentile(train_proba, 99):.3f}"
            )

            logger.info(
                f"学習データ 高確率件数(0.5以上): {(train_proba >= 0.5).sum():,}"
            )
            # ★ここまで追加
            
            self.model.target_version = 2
            joblib.dump(self.model, Config.MODEL_PATH)
            logger.info("モデルの学習と保存が完了しました。")
        else:
            try:
                self.model = joblib.load(Config.MODEL_PATH)
            except Exception as e:
                logger.error(f"モデルの読み込みに失敗しました: {e}")
                return False
        return self.model is not None

    def _inference(self, feature_dict: Dict, threshold: float) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
        """
        最新の指標データに基づいてAIが「上昇確率」を予測します。
        確率が高い銘柄に対し、期待値（EV）を計算してランキングを作成します。
        """
        if not feature_dict:
            logger.error("特徴量データが空です。有効な株価データが不足している可能性があります。")
            return pd.DataFrame(), pd.DataFrame(), 0.0

        # モデルが正常に準備できていない場合のガード
        if self.model is None:
            logger.error("AIモデルが準備できていないため、推論をスキップします。")
            return pd.DataFrame(), pd.DataFrame(), 0.0

        symbols = list(feature_dict.keys())
        features = pd.DataFrame([feature_dict[s] for s in symbols])
        
        # クラス数のチェック（学習データにTarget=1が不在の場合のIndexErrorを防止）
        proba = self.model.predict_proba(features[self.factory.FEATURE_COLS])
        if proba.shape[1] < 2:
            logger.error("AIモデルの学習データに正解（Target=1）が含まれていなかったため、推論をスキップします。")
            return pd.DataFrame(), pd.DataFrame(), 0.0
            
        probs = proba[:, 1]
        
        if self.return_model is None:
            logger.error(
                "回帰モデルが準備できていないため、推論をスキップします。"
            )
            return pd.DataFrame(), pd.DataFrame(), 0.0

        predicted_return = self.return_model.predict(
            features[self.factory.FEATURE_COLS]
        )

        res_df = pd.DataFrame({
            "symbol": symbols,
            "prob": probs,
            "Predicted_Return_10D": predicted_return
        })

        res_df = pd.concat(
            [res_df, features.reset_index(drop=True)],
            axis=1
        )
        
        # 期待値(EV)計算の刷新：乖離（Bias）を反発エネルギーとして加算
        # SlopeScoreは正規化済みSlope10を使用
        res_df["SlopeScore"] = res_df["Slope10"].clip(-0.01, 0.01) * 100
        
        # --- リスクリワード中心の期待値(EV)計算 ---
        
        # Risk (想定損失)
        # ATRが低すぎる銘柄でも最低3%、
        # ATRが高い銘柄はそのままリスクとして反映
        res_df["RiskWidth"] = (
            res_df["atr_ratio"] * Config.RISK_ATR_MULT
        ).clip(
            lower=Config.RISK_WIDTH_MIN
        )
        
        # --------------------------------------------------
        # RewardTarget 改良版
        # AI確率だけではなく
        # ・Bias25（反発余地）
        # ・Slope10（勢い）
        # を加味する
        # --------------------------------------------------
        
        bias_bonus = (
            res_df["Bias25"]
                .clip(
                    Config.REWARD_BIAS_MIN,
                    Config.REWARD_BIAS_MAX
                )
                .abs()
                * Config.REWARD_BIAS_WEIGHT
        )
        
        slope_bonus = (
            res_df["SlopeScore"]
                .clip(
                    Config.SLOPE_SCORE_MIN,
                    Config.SLOPE_SCORE_MAX
                )
                * Config.REWARD_SLOPE_WEIGHT
        )
        
        res_df["RewardTarget"] = (
              Config.REWARD_BASE
            + res_df["prob"] * Config.REWARD_PROB_WEIGHT
            + bias_bonus
            + slope_bonus
            + (
                res_df["Stage2_Score"]
                * Config.REWARD_STAGE2_WEIGHT
            )
            + (
                (
                    res_df["RS20"]
                    - Config.RS20_BASE
                ).clip(
                    Config.RS20_MIN,
                    Config.RS20_MAX
                )
                * Config.REWARD_RS20_WEIGHT
            )
        ).clip(
            lower=Config.REWARD_MIN,
            upper=Config.REWARD_MAX
        )
        
        # 本来の期待値公式
        res_df["EV_Raw"] = (
            (res_df["prob"] * res_df["RewardTarget"])
            - ((1.0 - res_df["prob"]) * res_df["RiskWidth"])
        )
        
        # デバッグ
        if logger.isEnabledFor(logging.DEBUG):
            debug_df = (
                res_df[
                    [
                        "symbol",
                        "prob",
                        "Bias25",
                        "SlopeScore",
                        "RewardTarget",
                        "RiskWidth",
                        "EV_Raw"
                    ]
                ]
                .sort_values("prob", ascending=False)
                .head(Config.DEBUG_TOP_N)
            )
            logger.debug("\n%s", debug_df.to_string(index=False))
        
        # 出来高確認スコア：1.2倍付近をピークにしつつ、下限を0.9に底上げして過度な除外を防止
        res_df["VolExpansionScore"] = (
            Config.VOL_EXPANSION_PEAK
            - (
                res_df["VolRatio"]
                - Config.VOL_EXPANSION_CENTER
            ).abs()
        ).clip(
            Config.VOL_EXPANSION_MIN,
            Config.VOL_EXPANSION_PEAK
        )
        
        # 加速度ボーナス：確率が低い銘柄(0.4未満)の場合、加速度がマイナスなら評価を大幅に下げる
        res_df["AccelBonus"] = np.where(
            res_df["SlopeAccel"] > 0,
            Config.ACCEL_BONUS_POSITIVE,
            np.where(
                res_df["prob"] < Config.HIGH_PROB_RELAX,
                Config.ACCEL_BONUS_NEGATIVE,
                Config.ACCEL_BONUS_NORMAL
            )
        )
        
        # 長期トレンドボーナス：Stage2（土台ができている）であれば評価を上乗せ
        res_df["SustainabilityBonus"] = (
            1.0
            + (
                res_df["Stage2_Score"]
                * Config.SUSTAINABILITY_STAGE2_WEIGHT
            )
        )
        
        res_df["EV"] = res_df["EV_Raw"] * res_df["VolExpansionScore"] * res_df["AccelBonus"] * res_df["SustainabilityBonus"]

        # ===== EV内訳デバッグ =====
        if logger.isEnabledFor(logging.DEBUG):
            debug_df = (
                res_df[
                    [
                        "symbol",
                        "prob",
                        "EV_Raw",
                        "VolExpansionScore",
                        "AccelBonus",
                        "SustainabilityBonus",
                        "EV"
                    ]
                ]
                .sort_values("prob", ascending=False)
                .head(Config.DEBUG_TOP_N)
            )
            logger.debug("\n%s", debug_df.to_string(index=False))
            
        # =========================
        
        max_prob = res_df['prob'].max()

        # ログの状況（最大確率が閾値以下）に対応するため、閾値を市場の最高値に合わせる動的調整
        adjusted_threshold = (
            min(
                threshold,
                max_prob * Config.DYNAMIC_THRESHOLD_RATIO
            )
            if max_prob > Config.DYNAMIC_THRESHOLD_TRIGGER
            else threshold
        )
        if adjusted_threshold < threshold:
            logger.info(f"市場全体の確率が低いため、閾値を {threshold:.3f} -> {adjusted_threshold:.3f} に調整しました。")
        
        logger.info(f"推論完了: {len(res_df)} 銘柄を評価中... (最大確率: {max_prob:.3f}, 動的閾値: {adjusted_threshold:.3f})")

        # =====================================================
        # 売り・警戒銘柄の検知ロジック（改善版）
        # =====================================================
        
        # MACDは2項目を別々に数えず、「強い悪化」のみを1項目として評価
        sell_score = (
            ((res_df["RSI"] > Config.SELL_RSI_HIGH)
             &
             (res_df["ret1"] < Config.SELL_RET1_RSI)).astype(int)
        
            # MACDが弱く、さらに20日トレンドも下降している場合のみ加点
            + (
                (
                    (res_df["MACD_Hist"] < -res_df["BB_STD"] * Config.SELL_MACD_BB_MULT)
                    &
                    (res_df["Slope20"] < Config.SELL_MACD_SLOPE20)
                ).astype(int)
            )
        
            + (
                (
                    (res_df["Close"] < res_df["SMA25"] * Config.SELL_SMA25_BREAK)
                    &
                    (res_df["ret1"] < Config.SELL_RET1_SMA)
                ).astype(int)
            )
        
            + (res_df["ret1"] < Config.SELL_RET1_DROP).astype(int)
        )
        
        # 売り判定は悪条件が2つ以上
        cond_sell = sell_score >= Config.SELL_SCORE_THRESHOLD

        # ===== 売り条件の内訳デバッグ（SELL判定がついた銘柄のみ表示） =====
        if logger.isEnabledFor(logging.DEBUG):
            debug_sell = pd.DataFrame({
                "symbol": res_df["symbol"],
                "RSI": ((res_df["RSI"] > Config.SELL_RSI_HIGH)&(res_df["ret1"] < Config.SELL_RET1_RSI)),
                "MACD1": (res_df["MACD_Hist"] < 0),
                "MACD2": (
                    (res_df["MACD_Hist"] < -res_df["BB_STD"] * Config.SELL_MACD_BB_MULT)
                    &
                    (res_df["Slope20"] < Config.SELL_MACD_SLOPE20)
                ),
                "SMA25": (
                    (res_df["Close"] < res_df["SMA25"] * Config.SELL_SMA25_BREAK)
                    &
                    (res_df["ret1"] < Config.SELL_RET1_SMA)
                ),
                "DROP": (res_df["ret1"] < Config.SELL_RET1_DROP),
                "SELL": cond_sell
            })
            sell_df = debug_sell[debug_sell["SELL"]]
            if not sell_df.empty:
                logger.debug("\n%s", sell_df.to_string(index=False))
        # =============================
        
        # 基本条件：出来高が極端に細りすぎているものは除外（流動性リスク回避）
        cond_tech = (
            (res_df["VolRatio"] > Config.TECH_VOLRATIO_MIN)
            & (res_df["VolVCP"] < Config.TECH_VOLVCP_MAX)
            & (res_df["Bias25"].between(Config.TECH_BIAS25_MIN,Config.TECH_BIAS25_MAX))
            & (res_df["ret5"].between(
                Config.PRECURSOR_RET5_MIN,
                Config.PRECURSOR_RET5_MAX
            ))
            & (res_df["Slope20"] > Config.SETUP_SLOPE20_MIN)
            & (
                res_df["SMA25"]
                <= res_df["SMA75"] * Config.SETUP_SMA75_RATIO
            )
        )
        cond_slope = (
            res_df["Slope20"] > Config.SLOPE20_MIN
        )
        cond_prob = (res_df["prob"] >= adjusted_threshold)

        logger.debug(f"adjusted_threshold = {adjusted_threshold:.6f}")
        logger.debug(f"cond_prob True件数 = {cond_prob.sum()}")

        if logger.isEnabledFor(logging.DEBUG):
            debug_df = (
                res_df[["symbol", "prob"]]
                .sort_values("prob", ascending=False)
                .head(Config.DEBUG_TOP_N)
            )
            logger.debug("\n%s", debug_df.to_string(index=False))

        logger.info(f"【条件別ヒット数】 AI確率({adjusted_threshold:.2f}以上): {cond_prob.sum()}, テクニカル合致: {(cond_tech & cond_slope).sum()}")
       
        # 売りシグナルフラグを付与
        res_df["is_sell_signal"] = (
            cond_sell &
            (res_df["Slope10"] < Config.SELL_SLOPE10_MAX)
        )

        # AIが非常に高い確率を出している場合、Slope条件を緩和して「下げ止まりからの反発」を拾う
        cond_slope_flexible = (res_df["Slope20"] > Config.SLOPE20_RELAXED) if max_prob > Config.HIGH_PROB_RELAX else cond_slope
        
        # ===========================
        # デバッグ（最終条件）
        # ===========================
        high_prob = res_df[cond_prob].copy()
        
        logger.info(f"AI高確率銘柄数: {len(high_prob)}")

        
        filtered = res_df[
            cond_prob &
            cond_tech &
            cond_slope_flexible &
            ~cond_sell &
            (res_df["EV"] > Config.EV_MIN)
        ].sort_values("EV", ascending=False)
        
        logger.info(f"filtered件数 = {len(filtered)}")
               
        if not filtered.empty:
            logger.info(
                "\n" +
                filtered[
                    ["symbol", "prob", "EV"]
                ]
                .head(Config.POTENTIAL_TOP_N)
                .to_string(index=False)
            )
            filtered["is_potential"] = False
            # -------------------------------
            # AI評価に合わせた銘柄タイプ判定
            # -------------------------------
            filtered["signal_type"] = "トレンド継続"
            
            # AIが非常に強気
            filtered.loc[
                (filtered["prob"] >= Config.SIGNAL_HONMEI_PROB) &
                (filtered["EV"] >= Config.SIGNAL_HONMEI_EV),
                "signal_type"
            ] = "★★本命"
            
            # AI高評価
            filtered.loc[
                (filtered["prob"] >= Config.SIGNAL_YURYOKU_PROB) &
                (filtered["EV"] >= Config.SIGNAL_YURYOKU_EV),
                "signal_type"
            ] = "★有力"
            
            # ブレイクアウト初動
            filtered.loc[
                (filtered["VolRatio"] < Config.BREAKOUT_VOL_MAX) &
                (filtered["ret5"] < Config.BREAKOUT_RET5_MAX),
                "signal_type"
            ] = "急騰予兆"

            if Config.DEBUG_TOP_FEATURES:

                debug_columns = (
                    ["symbol", "signal_type", "prob", "EV"] + self.factory.FEATURE_COLS
                    if Config.DEBUG_SHOW_ALL_FEATURES
                    else Config.DEBUG_FEATURE_COLUMNS
                )
            
                logger.info(
                    "\n===== TOP%d 特徴量 =====\n%s",
                    Config.POTENTIAL_TOP_N,
                    filtered[debug_columns]
                        .head(Config.POTENTIAL_TOP_N)
                        .to_string(index=False)
                )

        # 厳選フィルタで0件の場合の救済ロジック
        if filtered.empty and not res_df.empty:
            logger.info("厳選条件に合致する買い銘柄が0件のため、条件を緩和して潜在候補（Potential）を抽出します。")
            
            # 売りシグナルが出ておらず、最低限の流動性がある上位5銘柄
            cond_potential = (
                (~res_df["is_sell_signal"])
                & cond_tech
            )
            potential_df = res_df[cond_potential].sort_values("prob", ascending=False).head(Config.POTENTIAL_TOP_N)
            
            if not potential_df.empty:
                potential_df["is_potential"] = True
                potential_df["signal_type"] = "潜在候補(要監視)"
                filtered = potential_df
            else:
                filtered = pd.DataFrame()
            # ===== 初回抽出精度検証用ログ =====
            if not filtered.empty:
                audit_df = filtered.copy()

                audit_df["selection_route"] = np.where(
                    audit_df["is_potential"],
                    "救済候補",
                    "厳選候補"
                )

                audit_df["pass_prob"] = cond_prob.loc[audit_df.index]
                audit_df["pass_tech"] = cond_tech.loc[audit_df.index]
                audit_df["pass_slope"] = cond_slope_flexible.loc[audit_df.index]
                audit_df["pass_sell"] = (~cond_sell).loc[audit_df.index]
                audit_df["pass_EV"] = (
                    res_df["EV"] > Config.EV_MIN
                ).loc[audit_df.index]
    
                audit_columns = [
                    "symbol",
                    "selection_route",
                    "prob",
                    "EV",
                    "Close",
                    "Slope10",
                    "Slope20",
                    "SlopeCross",
                    "SlopeAccel",
                    "Bias25",
                    "ret5",
                    "VolRatio",
                    "VolVCP",
                    "Stage2_Score",
                    "RS20",
                    "pass_prob",
                    "pass_tech",
                    "pass_slope",
                    "pass_sell",
                    "pass_EV"
                ]
    
                audit_columns = [
                    col for col in audit_columns
                    if col in audit_df.columns
                ]
    
                logger.info(
                    "\n===== 初回抽出銘柄の判定内容 =====\n%s",
                    audit_df[audit_columns].to_string(index=False)
                )
        # ===== 検証ログここまで =====
        # 売り結果のまとめ
        sell_results = res_df[res_df["is_sell_signal"] == True].sort_values("ret1", ascending=True)

        return filtered, sell_results, max_prob

    def _notify(self, results: Tuple[pd.DataFrame, pd.DataFrame], symbols_df: pd.DataFrame, is_market_good: bool, max_prob: float):
        """最終的なランキング結果を整形し、LINEへ送信します。"""
        buy_results, sell_results = results
        name_map = dict(zip(symbols_df["コード"] + ".T", symbols_df["銘柄名"]))
        
        msg = [f"【AI厳選銘柄ランキング】(最大確率: {max_prob:.1%})"]
        if not is_market_good:
            msg.append("（⚠️地合い弱気・厳選モード）")

        is_potential_rescue = not buy_results.empty and buy_results.get("is_potential", pd.Series([False]*len(buy_results))).any()

        if buy_results.empty:
            msg.append("厳選・準候補ともに該当なし")
        elif is_potential_rescue:
            msg.append("厳選基準の該当なし")

        # 準候補（フィルタ落ちだが高確率）がある場合のヘッダー追加
        if is_potential_rescue:
            msg.append("\n【AI準候補・監視推奨】")
            if "summary_reason" in buy_results.columns:
                msg.append(f"（{buy_results['summary_reason'].iloc[0]}のため厳選除外）")

        if not buy_results.empty:
            for i, (_, row) in enumerate(buy_results.head(Config.POTENTIAL_TOP_N).iterrows(), 1):
                name = name_map.get(row['symbol'], "不明")

                # ポジションサイジングの計算
                # リスク額 = 総資金 * リスク率（地合いが悪い時は半分に）
                risk_amount = Config.PORTFOLIO_SIZE * (Config.RISK_PER_TRADE if is_market_good else Config.RISK_PER_TRADE * 0.5)
                # 損切り幅 = Close * (atr_ratio * ATR_MULT) ※ボラティリティに応じたリスク許容
                stop_width = row['Close'] * (row['atr_ratio'] * Config.TRAILING_STOP_ATR_MULT)
                # 推奨株数（S株対応：1株単位）
                # 予算内で買える最大数と、リスク管理上の推奨数の小さい方を採用
                recommended_units = max(1, int(min(risk_amount / stop_width, Config.PORTFOLIO_SIZE / row['Close'])))

                # ATRに基づく損切り目安 (2 * ATR)
                stop_loss_price = row["Close"] * (
                    1 - row["atr_ratio"] * Config.STOPLOSS_ATR_MULT
                )
                sig_type = row.get("signal_type", "不明")
                
                msg.append(f"{i}位 【{sig_type}】\n  {row['symbol']} {name[:8]}\n  価格:{row['Close']:.1f} (損切:{stop_loss_price:.1f})\n  S株推奨:{recommended_units}株\n  確率:{row['prob']:.1%} EV:{row['EV']:.2f}")

        # --- 過去の推奨銘柄の管理ロジック ---
        # 実行環境のタイムゾーンに依らず日本時間(JST)で日付を管理します。
        jst = timezone(timedelta(hours=9))
        today_jst = datetime.now(jst).date()

        # 履歴の読み込み（最高値とエントリー価格を管理）
        history_df = pd.DataFrame(columns=["date", "symbol", "highest_price", "entry_price"])
        if os.path.exists(Config.HISTORY_PATH):
            try:
                history_df = pd.read_csv(Config.HISTORY_PATH)
                history_df["date"] = pd.to_datetime(history_df["date"]).dt.date
                # 必要なカラムが不足している場合の補完
                if "highest_price" not in history_df.columns:
                    history_df["highest_price"] = np.nan
                if "entry_price" not in history_df.columns:
                    history_df["entry_price"] = np.nan
            except Exception as e:
                logger.error(f"履歴ファイルの読み込みに失敗しました: {e}")
        
        # 監視対象：本日より前に推奨された銘柄のみを抽出
        sell_results_for_notified_buys = pd.DataFrame()
        if not history_df.empty and not sell_results.empty:
            mask = history_df["date"] < today_jst
            monitored_symbols = history_df.loc[mask, "symbol"].tolist()
            
            # 現在の情報を抽出
            current_info = sell_results[sell_results['symbol'].isin(monitored_symbols)][
                ['symbol', 'Close', 'is_sell_signal', 'RSI', 'ret1', 'SMA25', 'MACD_Hist', 'atr_ratio']
            ]
            
            # 履歴データとマージ
            merged_monitored = history_df[mask].merge(current_info, on='symbol', how='inner')
            
            if not merged_monitored.empty:
                # 最高値の更新
                merged_monitored['highest_price'] = merged_monitored[['highest_price', 'Close']].max(axis=1)
                
                # タイムストップ判定（保有日数の計算）
                merged_monitored['holding_days'] = (today_jst - merged_monitored['date']).apply(lambda x: x.days)
                merged_monitored['is_time_stop'] = merged_monitored['holding_days'] >= Config.MAX_HOLDING_DAYS
                
                # 動的トレールストップ判定（ATRに基づく）
                merged_monitored['dynamic_stop_ratio'] = (merged_monitored['atr_ratio'] * Config.TRAILING_STOP_ATR_MULT).clip(0.04, 0.12)
                merged_monitored['is_trailing_stop'] = merged_monitored['Close'] < merged_monitored['highest_price'] * (1 - merged_monitored['dynamic_stop_ratio'])
                
                # 売り条件の統合（静的シグナル or トレール or タイムストップ）
                merged_monitored['should_sell'] = merged_monitored['is_sell_signal'] | merged_monitored['is_trailing_stop'] | merged_monitored['is_time_stop']
                sell_results_for_notified_buys = merged_monitored[merged_monitored['should_sell']]
                
                # 履歴側の最高値を更新して保存に備える
                for _, row in merged_monitored.iterrows():
                    history_df.loc[(history_df['symbol'] == row['symbol']) & (history_df['date'] == row['date']), 'highest_price'] = row['highest_price']

        # 本日の新規推奨銘柄を履歴に追加
        if not buy_results.empty:
            new_history = pd.DataFrame({
                "date": [today_jst] * len(buy_results), 
                "symbol": buy_results["symbol"].tolist(),
                "highest_price": buy_results["Close"].tolist(),
                "entry_price": buy_results["Close"].tolist()
            })
            history_df = pd.concat([history_df, new_history]).drop_duplicates(subset=["date", "symbol"])

        if not sell_results_for_notified_buys.empty:
            msg.append("\n【⚠️ 売り・手仕舞い警戒】")
            # 買い銘柄として通知されたものの中から、売りシグナルが出ているものを表示
            # ここでは、該当する銘柄全てを表示するように変更（head(3)は削除）
            for _, row in sell_results_for_notified_buys.iterrows():
                name = name_map.get(row['symbol'], "不明")
                
                # 理由の特定
                reason = "トレンド転換"
                if row.get("is_time_stop"): reason = f"タイムストップ({Config.MAX_HOLDING_DAYS}日経過)"
                elif row.get("is_trailing_stop"): reason = f"トレール下落({row['dynamic_stop_ratio']:.1%})"
                elif row["ret1"] < -0.05: reason = f"急落(前日比{row['ret1']:.1%})"
                elif row["RSI"] > 80: reason = f"買われすぎ(RSI:{row['RSI']:.0f})"
                elif row["Close"] < row["SMA25"] * 0.97: reason = f"25日線割れ({row['SMA25']:.1f})"
                elif row["MACD_Hist"] < 0: reason = "勢い低下"
                
                msg.append(f"・{row['symbol']} {name[:8]}\n  価格:{row['Close']:.1f} {reason} (RSI:{row['RSI']:.0f})")
            msg.append("※保有銘柄が含まれる場合は要注意")

            # 売りのシグナルが出た銘柄を監視リストから除外
            sold_symbols = sell_results_for_notified_buys['symbol'].tolist()
            history_df = history_df[~history_df['symbol'].isin(sold_symbols)]

        # 最終的な履歴を保存（新規買いの追加と売り銘柄の削除を反映）
        history_df.to_csv(Config.HISTORY_PATH, index=False)

        full_msg = "\n".join(msg)
        logger.info(f"LINE通知内容:\n{full_msg}")
        send_line(full_msg)
        logger.info("通知完了")

if __name__ == "__main__":
    try:
        StockScreener().run()
    except Exception as e:
        logger.exception("致命的なエラーが発生しました")
        send_line(f"システム停止エラー: {e}")
