# Ajinkya NextGen Additions (separate module)
# This file provides many analysis tools as a companion to the main app.
import math, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')

# Guarded optional imports
try:
    import pywt
    HAVE_PYWT = True
except Exception:
    HAVE_PYWT = False

try:
    import ruptures as rpt
    HAVE_RUPTURES = True
except Exception:
    HAVE_RUPTURES = False

try:
    from sklearn.linear_model import QuantileRegressor, RANSACRegressor, LinearRegression
    from sklearn.isotonic import IsotonicRegression
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    HAVE_SKLEARN = True
except Exception:
    HAVE_SKLEARN = False

try:
    import statsmodels.api as sm
    HAVE_STATSMODELS = True
except Exception:
    HAVE_STATSMODELS = False

# Risk metrics
def historical_var(returns, alpha=0.05):
    try:
        r = np.array(returns).astype(float)
        if r.size == 0:
            return 0.0
        return float(-np.quantile(r, alpha))
    except Exception:
        return 0.0

def cvar_expected_shortfall(returns, alpha=0.05):
    try:
        r = np.array(returns).astype(float)
        if r.size == 0:
            return 0.0
        q = np.quantile(r, alpha)
        tail = r[r <= q]
        if tail.size == 0:
            return float(-q)
        return float(-tail.mean())
    except Exception:
        return 0.0

# Simple Kalman smoother
def kalman_smooth(series):
    try:
        s = np.array(series.fillna(method='ffill').fillna(method='bfill')).astype(float)
        n = len(s)
        xhat = np.zeros(n); P = np.zeros(n)
        Q = 1e-5; R = np.var(s) * 0.01 + 1e-6
        xhat[0] = s[0]; P[0] = 1.0
        for k in range(1, n):
            xhatminus = xhat[k-1]; Pminus = P[k-1] + Q
            K = Pminus / (Pminus + R)
            xhat[k] = xhatminus + K*(s[k] - xhatminus)
            P[k] = (1 - K)*Pminus
        return pd.Series(xhat, index=series.index)
    except Exception:
        return series

# Wavelet denoise
def wavelet_denoise(series, wavelet='db4'):
    try:
        if not HAVE_PYWT:
            return series
        coeffs = pywt.wavedec(series.dropna(), wavelet, mode='per')
        sigma = (np.median(np.abs(coeffs[-1])))/0.6745 if len(coeffs) > 0 else 0
        uthresh = sigma * math.sqrt(2*math.log(max(2, len(series))))
        coeffs[1:] = [pywt.threshold(c, value=uthresh, mode='soft') for c in coeffs[1:]]
        rec = pywt.waverec(coeffs, wavelet, mode='per')[:len(series)]
        return pd.Series(rec, index=series.index)
    except Exception:
        return series

# Technical indicators: ATR, OBV, VWAP, RSI, ADX
def atr(df, n=14):
    try:
        high = df['high'].astype(float); low = df['low'].astype(float); close = df['close'].astype(float)
        tr1 = high - low; tr2 = (high - close.shift(1)).abs(); tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(n, min_periods=1).mean().fillna(method='bfill')
    except Exception:
        return pd.Series([0]*len(df), index=df.index)

def obv(df):
    try:
        close = df['close'].astype(float)
        vol = df['volume'].astype(float) if 'volume' in df.columns else pd.Series([0]*len(df))
        direction = np.sign(close.diff().fillna(0))
        return (direction * vol).cumsum().fillna(0)
    except Exception:
        return pd.Series([0]*len(df), index=df.index)

def vwap(df):
    try:
        typical = (df['high'] + df['low'] + df['close']) / 3.0
        v = df['volume'].astype(float) if 'volume' in df.columns else pd.Series([0]*len(df))
        denom = v.cumsum().replace(0, np.nan)
        return (typical * v).cumsum() / denom
    except Exception:
        return pd.Series([np.nan]*len(df), index=df.index)

def rsi(df, n=14):
    try:
        delta = df['close'].diff()
        up = delta.clip(lower=0).rolling(n).mean()
        down = -delta.clip(upper=0).rolling(n).mean()
        rs = up / (down.replace(0, np.nan))
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)
    except Exception:
        return pd.Series([50]*len(df), index=df.index)

# Directional accuracy and hit rate
def directional_accuracy(preds, actuals):
    try:
        preds = np.array(preds); actuals = np.array(actuals)
        if preds.size < 2 or actuals.size < 2: return 0.0
        return float(np.mean(np.sign(np.diff(preds)) == np.sign(np.diff(actuals))))
    except Exception:
        return 0.0

def hit_rate(preds, actuals):
    try:
        preds = np.array(preds); actuals = np.array(actuals)
        if preds.size < 2 or actuals.size < 2: return 0.0
        return float(np.mean(np.sign(np.diff(preds)) == np.sign(np.diff(actuals))))
    except Exception:
        return 0.0

# Simple backtest helpers
def apply_transaction_costs(returns, cost_per_trade=0.0005):
    try:
        r = np.array(returns).astype(float); trades = (r != 0).astype(float)
        return r - trades * cost_per_trade
    except Exception:
        return returns

def max_drawdown(price_series):
    try:
        p = np.array(price_series).astype(float)
        if p.size == 0: return 0.0
        peak = np.maximum.accumulate(p); dd = (p - peak) / peak
        return float(np.min(dd))
    except Exception:
        return 0.0

# Walk-forward backtest (simple)
def walk_forward_backtest(df_features, model_fit_func, n_splits=5, test_size=0.2, metric_func=None):
    results = []; n = len(df_features)
    if n < 30: return {'note':'insufficient data', 'n': n}
    split_size = int((1.0 / (n_splits + 1)) * n)
    for i in range(n_splits):
        train_end = split_size * (i+1); test_start = train_end; test_end = min(n, test_start + int(n * test_size))
        if test_start >= test_end: break
        train = df_features.iloc[:train_end]; test = df_features.iloc[test_start:test_end]
        X_train = train.drop(columns=['target'], errors='ignore').values; y_train = train['target'].values if 'target' in train.columns else train.iloc[:,0].values
        X_test = test.drop(columns=['target'], errors='ignore').values; y_test = test['target'].values if 'target' in test.columns else test.iloc[:,0].values
        try:
            predict = model_fit_func(X_train, y_train); y_pred = predict(X_test)
            sc = metric_func(y_test, y_pred) if metric_func else None
            results.append({'train_end': train_end, 'test_len': len(y_test), 'metric': sc, 'directional_acc': float(np.sum(np.sign(np.diff(y_pred))==np.sign(np.diff(y_test)))/max(1,len(y_test)-1))})
        except Exception as e:
            results.append({'error': str(e)})
    return results

# Quantile regressor wrapper
def quantile_predictor(X_train, y_train, quantile=0.5):
    try:
        if HAVE_SKLEARN:
            qr = QuantileRegressor(quantile=quantile, alpha=0).fit(X_train, y_train)
            return lambda Xn: qr.predict(Xn)
        med = np.median(y_train) if len(y_train)>0 else 0
        return lambda Xn: np.full((Xn.shape[0],), med)
    except Exception:
        med = np.median(y_train) if len(y_train)>0 else 0
        return lambda Xn: np.full((Xn.shape[0],), med)

# PCA helper
def pca_features(df, n_components=3):
    try:
        if not HAVE_SKLEARN: return pd.DataFrame()
        num = df.select_dtypes(include=[np.number]).fillna(0)
        scaler = StandardScaler(); Xs = scaler.fit_transform(num)
        pca = PCA(n_components=min(n_components, Xs.shape[1])); comps = pca.fit_transform(Xs)
        cols = [f'pc_{i+1}' for i in range(comps.shape[1])]
        return pd.DataFrame(comps, columns=cols, index=num.index)
    except Exception:
        return pd.DataFrame()

# Tools listing
def list_nextgen_tools():
    return [n for n in globals().keys() if n.startswith(('kalman','wavelet','atr','obv','vwap','rsi','directional','hit_rate','quantile','walk_forward','pca'))]
