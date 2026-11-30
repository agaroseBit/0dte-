"""0DTE 期权看板（Streamlit 版）。

数据源：yfinance 抓取 Yahoo Finance 公开数据，免费、无需 API Key。
已知限制：
  * 行情为延迟数据（美股期权通常延迟约 15 分钟），不能作为实盘下单依据；
  * Yahoo 对高频请求会限流，这里用「缓存 + 指数退避重试」降低触发概率，
    但仍不适合秒级轮询；
  * 仅供盘前观察、策略验证与复盘。

本地运行：
    streamlit run app.py
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

MARKET_TZ = ZoneInfo("America/New_York")
PRESET_SYMBOLS = ("SPY", "QQQ", "IWM", "DIA", "NVDA", "TSLA")
NUMERIC_COLUMNS = ("lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility")

CALL_COLOR = "#16a34a"
CALL_FILL = "rgba(22, 163, 74, 0.40)"
PUT_COLOR = "#dc2626"
PUT_FILL = "rgba(220, 38, 38, 0.40)"
SPOT_COLOR = "#111827"

st.set_page_config(page_title="0DTE 期权看板", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _safe_float(value) -> float | None:
    """转成有限浮点数，失败返回 None。"""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(num) or num in (float("inf"), float("-inf")):
        return None
    return num


def _retry(func, attempts: int = 3, base_delay: float = 1.5):
    """Yahoo 偶发限流/超时，做几次指数退避重试。"""
    last_error: Exception | None = None
    for i in range(attempts):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if i < attempts - 1:
                time.sleep(base_delay * 2**i)
    raise last_error  # type: ignore[misc]


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    """取数值列并填 0；列不存在时返回全 0，避免图表因缺列崩溃。"""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index, dtype="float64")


def _na_series(df: pd.DataFrame, name: str) -> pd.Series:
    """取数值列但不填 0（表格里缺数据就显示空）。"""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(float("nan"), index=df.index, dtype="float64")


def _sum_column(df: pd.DataFrame, name: str) -> float:
    return float(_column(df, name).sum())


def _pcr(put_value: float, call_value: float) -> str:
    return f"{put_value / call_value:.2f}" if call_value else "—"


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


def _expiration_label(expiration: str, today: date) -> str:
    days = (date.fromisoformat(expiration) - today).days
    if days <= 0:
        return f"{expiration} · 今日到期（0DTE）"
    if days == 1:
        return f"{expiration} · 明日到期（1DTE）"
    return f"{expiration} · {days} 天后到期"


def _pick_symbol(symbol: str) -> None:
    st.session_state["symbol"] = symbol


# --------------------------------------------------------------------------- #
# 数据获取（带缓存与重试）
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=300, show_spinner=False)
def get_expirations(symbol: str) -> list[str]:
    """标的全部期权到期日（升序），缓存 5 分钟。"""
    def fetch():
        expirations = yf.Ticker(symbol).options
        if not expirations:
            raise RuntimeError("Yahoo 返回空到期日列表；不能据此判断标的没有期权。")
        return sorted(str(item) for item in expirations)
    # 空结果也参与有限重试；异常不会作为成功结果缓存 5 分钟。
    return _retry(fetch)


def _fetch_spot(symbol: str) -> float | None:
    """现价：fast_info → 最近 1 分钟收盘 → info，逐级兜底。"""
    ticker = yf.Ticker(symbol)

    try:
        fast = ticker.fast_info
        for key in ("last_price", "regular_market_price"):
            try:
                price = _safe_float(fast[key])
            except Exception:  # noqa: BLE001
                price = _safe_float(getattr(fast, key, None))
            if price:
                return price
    except Exception:  # noqa: BLE001
        pass

    try:
        history = ticker.history(period="1d", interval="1m", auto_adjust=False)
        if not history.empty:
            price = _safe_float(history["Close"].dropna().iloc[-1])
            if price:
                return price
    except Exception:  # noqa: BLE001
        pass

    try:
        info = ticker.info
        return _safe_float(info.get("regularMarketPrice")) or _safe_float(info.get("previousClose"))
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_spot(symbol: str):
    price = _fetch_spot(symbol)
    return price, datetime.now(MARKET_TZ).isoformat()


def _format_time(value) -> str:
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return "未提供" if pd.isna(stamp) else stamp.tz_convert(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def _trade_times(df: pd.DataFrame) -> pd.Series:
    values = df["lastTradeDate"] if "lastTradeDate" in df.columns else pd.Series(pd.NaT, index=df.index)
    return pd.to_datetime(values, utc=True, errors="coerce")


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    if "strike" not in df.columns:
        return pd.DataFrame({"strike": pd.Series(dtype="float64")})
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True)


@st.cache_data(ttl=60, show_spinner=False)
def get_chain(symbol: str, expiration: str):
    """指定到期日的看涨 / 看跌期权链，数值化并按行权价排序，缓存 60 秒。"""
    def fetch():
        chain = yf.Ticker(symbol).option_chain(expiration)
        if chain.calls is None or chain.puts is None or (chain.calls.empty and chain.puts.empty):
            raise RuntimeError("Yahoo 返回空期权链，请稍后重试。")
        return chain
    chain = _retry(fetch)
    return _clean_frame(chain.calls), _clean_frame(chain.puts), datetime.now(MARKET_TZ).isoformat()


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """有效双边报价才计算中间价；回退成交价单独标记。"""
    df = frame.copy()
    bid = _na_series(df, "bid")
    ask = _na_series(df, "ask")
    last = _na_series(df, "lastPrice")
    finite = lambda values: values.notna() & ~values.isin([float("inf"), float("-inf")])
    valid = finite(bid) & finite(ask) & (bid > 0) & (ask >= bid)
    df["mid"] = ((bid + ask) / 2.0).where(valid)
    df["referencePrice"] = df["mid"].fillna(last.where(finite(last) & (last > 0)))
    df["priceSource"] = "无有效价格"
    df.loc[df["referencePrice"].notna(), "priceSource"] = "最新成交价（回退）"
    df.loc[valid, "priceSource"] = "买卖中间价"
    df["spreadPct"] = ((ask - bid) / df["mid"] * 100).where(valid)
    return df


def _strike_window(df: pd.DataFrame, spot: float | None, pct: float) -> pd.DataFrame:
    if not spot:
        return df
    low, high = spot * (1 - pct / 100), spot * (1 + pct / 100)
    return df[(df["strike"] >= low) & (df["strike"] <= high)]


def _nearest_strikes(df: pd.DataFrame, spot: float | None, count: int = 10) -> pd.DataFrame:
    if not spot or df.empty:
        return df
    closest = (df["strike"] - spot).abs().nsmallest(min(count, len(df))).index
    return df.loc[closest].sort_values("strike")


def _atm_iv(df: pd.DataFrame, spot: float | None) -> float | None:
    if not spot or df.empty or "impliedVolatility" not in df.columns:
        return None
    row = df.loc[(df["strike"] - spot).abs().idxmin()]
    value = _safe_float(row["impliedVolatility"])
    return None if value is None or value <= 0 else value * 100


# --------------------------------------------------------------------------- #
# 图表
# --------------------------------------------------------------------------- #
def _volume_figure(calls, puts, spot, symbol, expiration) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=("看涨期权 Calls", "看跌期权 Puts"),
    )

    for row, df, prefix, color, fill in (
        (1, calls, "Call", CALL_COLOR, CALL_FILL),
        (2, puts, "Put", PUT_COLOR, PUT_FILL),
    ):
        if df.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=df["strike"],
                y=_column(df, "volume"),
                name=f"{prefix} 成交量",
                marker_color=color,
                hovertemplate="行权价 %{x}<br>成交量 %{y:,.0f}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=df["strike"],
                y=_column(df, "openInterest"),
                name=f"{prefix} 持仓量",
                marker_color=fill,
                hovertemplate="行权价 %{x}<br>持仓量 %{y:,.0f}<extra></extra>",
            ),
            row=row,
            col=1,
        )

    if spot:
        for row in (1, 2):
            fig.add_vline(
                x=spot,
                line_dash="dash",
                line_color=SPOT_COLOR,
                line_width=1,
                row=row,
                col=1,
            )

    title = f"{symbol} · {expiration} · 成交量 / 持仓量"
    if spot:
        title += f"（现价 {spot:,.2f}）"

    fig.update_layout(
        title=title,
        barmode="group",
        height=700,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
        margin=dict(l=60, r=20, t=100, b=40),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="行权价", row=2, col=1)
    fig.update_yaxes(title_text="数量", row=1, col=1)
    fig.update_yaxes(title_text="数量", row=2, col=1)
    return fig


def _iv_figure(calls, puts, spot, symbol, expiration, cap=None) -> go.Figure:
    fig = go.Figure()

    for df, name, color in ((calls, "Call IV", CALL_COLOR), (puts, "Put IV", PUT_COLOR)):
        if df.empty or "impliedVolatility" not in df.columns:
            continue
        iv = pd.to_numeric(df["impliedVolatility"], errors="coerce") * 100.0
        iv = iv.where(iv > 0)
        keep = iv.notna() if cap is None else iv.notna() & (iv <= cap)
        fig.add_trace(
            go.Scatter(
                x=df.loc[keep, "strike"],
                y=iv[keep],
                mode="markers+lines",
                name=name,
                line=dict(color=color, width=2),
                marker=dict(color=color, size=6),
                hovertemplate="行权价 %{x}<br>IV %{y:.1f}%<extra></extra>",
            )
        )

    if spot:
        fig.add_vline(
            x=spot,
            line_dash="dash",
            line_color=SPOT_COLOR,
            line_width=1,
            annotation_text=f"现价 {spot:,.2f}",
            annotation_position="top",
        )

    fig.update_layout(
        title=f"{symbol} · {expiration} · 隐含波动率曲线",
        height=520,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=60, r=20, t=90, b=40),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="行权价")
    fig.update_yaxes(title_text="隐含波动率（%）")
    return fig


def _premium_figure(calls, puts, spot, symbol, expiration) -> go.Figure:
    fig = go.Figure()

    for df, name, color in ((calls, "Call", CALL_COLOR), (puts, "Put", PUT_COLOR)):
        if df.empty:
            continue
        price = df["mid"].where(df["mid"] > 0)
        fig.add_trace(
            go.Scatter(
                x=df["strike"],
                y=price,
                mode="markers+lines",
                name=f"{name} 中间价",
                connectgaps=False,
                line=dict(color=color, width=2),
                marker=dict(color=color, size=6),
                hovertemplate="行权价 %{x}<br>中间价 $%{y:.2f}<extra></extra>",
            )
        )

        fallback = df["priceSource"].eq("最新成交价（回退）")
        if fallback.any():
            fig.add_trace(go.Scatter(
                x=df.loc[fallback, "strike"],
                y=df.loc[fallback, "referencePrice"],
                mode="markers",
                name=f"{name} 最新成交价（回退）",
                marker=dict(color=color, size=9, symbol="x"),
                customdata=[_format_time(value) for value in _trade_times(df.loc[fallback])],
                hovertemplate="行权价 %{x}<br>最新成交价 $%{y:.2f}<br>成交时间 %{customdata}<extra></extra>",
            ))

    if spot:
        fig.add_vline(
            x=spot,
            line_dash="dash",
            line_color=SPOT_COLOR,
            line_width=1,
            annotation_text=f"现价 {spot:,.2f}",
            annotation_position="top",
        )

    fig.update_layout(
        title=f"{symbol} · {expiration} · 权利金（中间价 / 回退成交价）",
        height=520,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=60, r=20, t=90, b=40),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="行权价")
    fig.update_yaxes(title_text="权利金（美元 / 标的单位）")
    return fig


def _table_frame(calls: pd.DataFrame, puts: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for kind, df in (("Call", calls), ("Put", puts)):
        if df.empty:
            continue
        if "impliedVolatility" in df.columns:
            iv = pd.to_numeric(df["impliedVolatility"], errors="coerce") * 100
        else:
            iv = pd.Series(float("nan"), index=df.index, dtype="float64")
        itm = (
            df["inTheMoney"].map({True: "是", False: "否"}).fillna("—")
            if "inTheMoney" in df.columns
            else "—"
        )
        frames.append(
            pd.DataFrame(
                {
                    "类型": kind,
                    "行权价": df["strike"],
                    "最新价": _na_series(df, "lastPrice").round(3),
                    "买价": _na_series(df, "bid").round(3),
                    "卖价": _na_series(df, "ask").round(3),
                    "中间价": df["mid"].round(3),
                    "参考价": df["referencePrice"].round(3),
                    "参考价来源": df["priceSource"],
                    "最后成交时间（美东）": _trade_times(df).map(_format_time),
                    "买卖价差%": df["spreadPct"].round(1),
                    "成交量": _na_series(df, "volume"),
                    "持仓量": _na_series(df, "openInterest"),
                    "隐含波动率%": iv.round(1),
                    "价内": itm,
                    "合约代码": df["contractSymbol"] if "contractSymbol" in df.columns else "—",
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------- #
# 页面
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("📊 0DTE 期权看板")
    st.caption(
        "数据来自 yfinance / Yahoo Finance（免费、无需 API Key）。"
        "**期权行情通常延迟约 15 分钟**，仅供盘前观察、策略验证与复盘，切勿用于实盘交易。"
    )

    if "symbol" not in st.session_state:
        st.session_state["symbol"] = "SPY"

    with st.sidebar:
        st.subheader("查询参数")
        st.text_input("标的代码", key="symbol", help="美股 / ETF 代码，例如 SPY、QQQ、AAPL")
        quick = st.columns(3)
        for index, ticker in enumerate(PRESET_SYMBOLS):
            quick[index % 3].button(
                ticker,
                key=f"pick_{ticker}",
                on_click=_pick_symbol,
                args=(ticker,),
                width="stretch",
            )
        st.caption("以上为常用 0DTE 标的，点按钮即可切换。")
        st.divider()
        if st.button("🔄 刷新数据", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption("刷新会清空缓存并重新请求 Yahoo，短时间内频繁点击容易触发限流。")

    symbol = (st.session_state.get("symbol") or "").strip().upper()
    if not symbol:
        st.warning("请先在左侧输入标的代码。")
        st.stop()

    with st.spinner(f"正在获取 {symbol} 的期权到期日…"):
        try:
            expirations = get_expirations(symbol)
        except Exception as exc:  # noqa: BLE001
            logging.exception("Failed to fetch Yahoo option expirations for %s", symbol)
            st.error(f"暂时无法获取 {symbol} 的期权到期日。")
            st.info("可能是数据源空响应、限流、云端网络访问失败，或代码不支持期权。请等几分钟后用左侧「刷新数据」重试；此提示不代表标的一定没有期权。")
            with st.expander("查看诊断信息"):
                st.code(f"标的：{symbol}\nyfinance：{yf.__version__}\n错误：{type(exc).__name__}: {exc}")
                st.caption("若本地正常而云端持续失败，请查看右下角 Manage app 中的运行日志，以确认数据源响应。")
            st.stop()

    if not expirations:
        st.error(f"{symbol} 没有可用的期权到期日：请确认代码正确、该标的确实有期权。")
        st.stop()

    today = datetime.now(MARKET_TZ).date()
    labels = {expiration: _expiration_label(expiration, today) for expiration in expirations}
    default_index = next(
        (index for index, expiration in enumerate(expirations) if expiration == today.isoformat()),
        0,
    )

    with st.sidebar:
        expiration = st.selectbox(
            "到期日",
            options=expirations,
            index=default_index,
            format_func=labels.get,
        )
        if today.isoformat() in expirations:
            st.caption("默认选中今天到期的合约；「今天」按美东时间判断。")
        else:
            st.caption("今天没有到期合约，已选中最近的到期日；「今天」按美东时间判断。")
        window_pct = st.slider(
            "行权价范围（现价 ±%）",
            min_value=0.5,
            max_value=10.0,
            value=3.0,
            step=0.5,
        )

    with st.spinner(f"正在拉取 {symbol} {expiration} 的期权链…"):
        try:
            spot, spot_fetched = get_spot(symbol)
        except Exception:  # noqa: BLE001
            spot, spot_fetched = None, None
        try:
            calls, puts, chain_fetched = get_chain(symbol, expiration)
        except Exception as exc:  # noqa: BLE001
            st.error(f"拉取期权链失败：{exc}")
            st.info("Yahoo 偶尔会限流或超时。等 1~2 分钟再点「刷新数据」，或换一个标的试试。")
            st.stop()

    if calls.empty and puts.empty:
        st.warning(f"{expiration} 的期权链为空：可能该标的当天没有合约，或数据源暂时缺失。")
        st.stop()

    calls = _prepare(calls)
    puts = _prepare(puts)
    window_calls = _strike_window(calls, spot, window_pct)
    window_puts = _strike_window(puts, spot, window_pct)
    if spot and window_calls.empty and window_puts.empty:
        st.warning(f"现价 ±{window_pct:.1f}% 内没有合约，已改为显示现价附近最近的 10 个行权价。")
        window_calls = _nearest_strikes(calls, spot, 10)
        window_puts = _nearest_strikes(puts, spot, 10)

    call_volume = _sum_column(calls, "volume")
    put_volume = _sum_column(puts, "volume")
    call_oi = _sum_column(calls, "openInterest")
    put_oi = _sum_column(puts, "openInterest")
    dte_days = max((date.fromisoformat(expiration) - today).days, 0)

    st.subheader(f"{symbol} · 到期日 {expiration} · {dte_days} DTE")
    st.caption(f"当前美东时间：{datetime.now(MARKET_TZ).strftime('%Y-%m-%d %H:%M:%S %Z')}；DTE 按美东日历日计算。")
    st.caption(
        f"现价抓取时间：{_format_time(spot_fetched)}；期权链抓取时间：{_format_time(chain_fetched)}。"
        "抓取时间随缓存保留，不代表行情更新时间；当前现价接口未提供对应报价时间。"
    )
    trade_times = pd.concat([_trade_times(calls), _trade_times(puts)]).dropna()
    if not trade_times.empty:
        st.caption(
            f"链内合约最后成交时间范围（美东）：{_format_time(trade_times.min())} ～ {_format_time(trade_times.max())}。"
            "这是各合约最后一笔成交的时间范围，不是买卖报价时间，也不能据此确定成交量所属交易日；"
            "数据源未提供成交量交易日和持仓量统计日期。"
        )
    else:
        st.caption("数据源未提供合约成交时间、成交量交易日和持仓量统计日期。")

    first_row = st.columns(4)
    first_row[0].metric("标的现价", f"${spot:,.2f}" if spot else "—")
    first_row[1].metric("看涨成交量", f"{call_volume:,.0f}")
    first_row[2].metric("看跌成交量", f"{put_volume:,.0f}")
    first_row[3].metric("Put/Call（成交量）", _pcr(put_volume, call_volume))

    second_row = st.columns(4)
    second_row[0].metric("看涨持仓量", f"{call_oi:,.0f}")
    second_row[1].metric("看跌持仓量", f"{put_oi:,.0f}")
    second_row[2].metric("平值 IV（Call）", _fmt_pct(_atm_iv(calls, spot)))
    second_row[3].metric("平值 IV（Put）", _fmt_pct(_atm_iv(puts, spot)))

    if spot:
        low = spot * (1 - window_pct / 100)
        high = spot * (1 + window_pct / 100)
        st.caption(
            f"当前窗口：现价 ±{window_pct:.1f}%（${low:,.2f} ~ ${high:,.2f}），"
            f"{len(window_calls)} 个 Call / {len(window_puts)} 个 Put 合约；"
            "上方成交量、持仓量为全链合计。"
        )
    else:
        st.caption("没有取到现价，图中显示全部行权价；上方成交量、持仓量为全链合计。")

    tab_volume, tab_iv, tab_premium, tab_table = st.tabs(
        ["成交量 / 持仓量", "隐含波动率", "权利金", "数据表"]
    )

    with tab_volume:
        st.plotly_chart(
            _volume_figure(window_calls, window_puts, spot, symbol, expiration),
            width="stretch",
        )
        st.caption("成交量显示交易活跃度，不能单凭成交量判断买卖方向或资金净流入；持仓量显示未平仓合约存量。上下两图共用行权价横轴，竖虚线为现价。")

    with tab_iv:
        iv_range = st.radio(
            "IV 显示范围",
            options=["0–200%（默认）", "全部"],
            horizontal=True,
            label_visibility="collapsed",
        )
        cap = 200.0 if iv_range.startswith("0") else None
        st.plotly_chart(
            _iv_figure(window_calls, window_puts, spot, symbol, expiration, cap),
            width="stretch",
        )
        st.caption(
            "这里展示数据源返回的年化 IV，未重新反算。曲线形状及 Call / Put 差异不能直接解释为资金方向或下行保护溢价。"
            "临近到期、深度实值或报价稀疏时，IV 可能对报价误差很敏感；请结合买卖价差和成交时间判断异常点。"
            "默认仅显示 0–200% 的有效数值；此范围筛选不等于数据质量验证。"
        )

    with tab_premium:
        st.plotly_chart(
            _premium_figure(window_calls, window_puts, spot, symbol, expiration),
            width="stretch",
        )
        st.caption("有效双边报价（买价 > 0 且卖价 ≥ 买价）才计算中间价。无有效双边报价时，最新成交价以叉号单独展示，可能来自较早交易；两者均缺失则留空。买卖价差%仅基于有效双边报价计算。价格单位为美元 / 标的单位，未乘合约乘数。")

    with tab_table:
        table = _table_frame(window_calls, window_puts)
        if table.empty:
            st.info("当前窗口没有合约，试着放宽左侧的行权价范围。")
        else:
            st.dataframe(table, hide_index=True, width="stretch", height=520)
            st.download_button(
                "⬇️ 下载 CSV",
                data=table.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{symbol}_{expiration}_options.csv",
                mime="text/csv",
            )
        st.caption("字段：成交量为数据源报告的交易日累计成交合约数，所属交易日未提供；持仓量为最近可用的未平仓合约存量，统计日期未提供。IV 为年化隐含波动率；最后成交时间不是买卖报价时间；参考价来源标明是否回退至最新成交价；价内 = 是否实值（in the money）。")

    st.divider()
    st.caption(
        "⚠️ 数据来自 Yahoo Finance，可能存在延迟、缺失或错误；"
        "本工具仅用于学习与研究，不构成任何投资建议。实盘请使用券商或付费实时行情。"
    )


if __name__ == "__main__":
    main()
