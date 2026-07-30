import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime

# ===================== 页面基础配置 =====================
st.set_page_config(page_title="A股量化监控工具", layout="wide")
st.title("📊 A股量化交易监控 + 重整评估系统")
st.caption("基于量价特征识别量化强度，匹配专属评估模型输出操作指引")

# ===================== 核心评估模型（与咱们的共识完全一致） =====================
EVAL_MODEL = {
    "预重整ST股（如*ST亿晶）": {
        "logic": "消息真空期量化主导=阴跌磨底；节点利好催化=脉冲反弹；核心看重整进度，量化仅影响短期节奏",
        "op_guide": {
            "high": "量化资金主导流出，短期继续弱势阴跌，不抄底，等待债权和解/法院受理等核心信号",
            "mid": "存量资金博弈，震荡为主，跌破关键支撑位止损，反弹不追高",
            "low": "散户交易主导，流动性低迷，无操作价值，观望为主"
        }
    },
    "重整完成股（如新研股份）": {
        "logic": "箱体磨底阶段，量化资金以做T和波段减持为主，无独立行情，跟随小票beta波动",
        "op_guide": {
            "high": "量化做T+财投减持压制，箱体上沿减仓，下沿接回，不追高",
            "mid": "存量博弈，震荡格局不变，2.7-3.1元区间操作，跌破2.7元止损",
            "low": "交易清淡，磨底延续，躺平等催化，无需频繁操作"
        }
    },
    "运营商权重（如中国电信）": {
        "logic": "机构配置+高股息防御属性，量化资金影响小，波动窄，看大盘风险偏好",
        "op_guide": {
            "high": "机构调仓导致小幅波动，不改防御趋势，回调即是加仓点，长期持有吃股息",
            "mid": "正常震荡，6-6.2元区间持有，跌破6元加仓",
            "low": "成交平稳，无资金异动，持有不动即可"
        }
    },
    "科技成长股（如金宏气体）": {
        "logic": "赛道beta主导，量化资金会放大涨跌趋势，下降通道加速杀跌，上升通道加速上涨",
        "op_guide": {
            "high": "量化顺势砸盘，下降通道中反弹即是减仓窗口，不抄底",
            "mid": "跟随赛道波动，趋势未反转前不重仓，逢高减仓",
            "low": "资金关注度下降，缩量阴跌，观望为主"
        }
    }
}

# ===================== 量化识别核心函数 =====================
def calc_quant_score(stock_code, start_date, end_date):
    try:
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        
        df = ak.stock_zh_a_hist(
            symbol=stock_code, 
            period="daily", 
            start_date=start_str, 
            end_date=end_str,
            adjust="qfq"
        )
        if df.empty:
            return None, "未获取到行情数据，请检查股票代码和日期范围"
        
        df = df.sort_values("日期").reset_index(drop=True)
        
        # 指标1：成交量均匀度
        vol_mean = df["成交量"].mean()
        vol_std = df["成交量"].std()
        vol_cv = vol_std / vol_mean if vol_mean != 0 else 999
        score1 = max(0, min(25, 25 * (1 - vol_cv)))
        
        # 指标2：换手率稳定性
        turnover_mean = df["换手率"].mean()
        turnover_std = df["换手率"].std()
        turnover_cv = turnover_std / turnover_mean if turnover_mean != 0 else 999
        score2 = max(0, min(20, 20 * (1 - turnover_cv)))
        
        # 指标3：价格平滑度
        df["body"] = abs(df["收盘"] - df["开盘"])
        df["shadow"] = df["最高"] - df["最低"] - df["body"]
        shadow_ratio = (df["shadow"] / df["最高"]).mean()
        score3 = max(0, min(20, 20 * (1 - shadow_ratio * 10)))
        
        # 指标4：振幅稳定性
        amp_series = df["最高"] / df["最低"] - 1
        amp_mean = amp_series.mean()
        amp_std = amp_series.std()
        amp_cv = amp_std / amp_mean if amp_mean != 0 else 999
        score4 = max(0, min(20, 20 * (1 - amp_cv)))
        
        # 指标5：量价相关性
        df["ret"] = df["收盘"].pct_change()
        vol_price_corr = abs(df["成交量"].corr(df["ret"]))
        score5 = max(0, min(15, 15 * (1 - vol_price_corr)))
        
        total_score = round(score1 + score2 + score3 + score4 + score5, 1)
        
        # 等级判定
        if total_score >= 80:
            level = "极高"
            level_desc = "量化资金高度控盘，交易节奏规律性极强，涨跌均会被放大"
        elif total_score >= 60:
            level = "较高"
            level_desc = "量化交易占比高，波段和做T特征明显，散户跟风容易被洗"
        elif total_score >= 40:
            level = "中等"
            level_desc = "量化+散户混合交易，有一定规律性，同时受消息面影响"
        elif total_score >= 20:
            level = "较低"
            level_desc = "散户交易主导，量化资金参与度低，走势随板块情绪波动"
        else:
            level = "极低"
            level_desc = "几乎无量化资金参与，成交清淡，走势完全由基本面和消息面驱动"
        
        detail = {
            "成交量均匀度得分": round(score1, 1),
            "换手率稳定性得分": round(score2, 1),
            "价格平滑度得分": round(score3, 1),
            "振幅稳定性得分": round(score4, 1),
            "量价相关性得分": round(score5, 1),
            "综合量化强度评分": total_score,
            "量化等级": level,
            "等级说明": level_desc,
            "分析天数": len(df),
            "区间涨跌幅": f"{round((df.iloc[-1]['收盘'] / df.iloc[0]['收盘'] - 1) * 100, 2)}%"
        }
        return detail, None
    
    except Exception as e:
        return None, f"数据获取失败：{str(e)}"

# ===================== 网页侧边栏输入区 =====================
with st.sidebar:
    st.header("⚙️ 参数设置")
    stock_code = st.text_input("股票代码（6位数字）", value="300159", max_chars=6)
    stock_type = st.selectbox(
        "选择评估模型",
        list(EVAL_MODEL.keys()),
        index=1
    )
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("开始日期", value=pd.to_datetime("2026-07-01"))
    with col2:
        end_date = st.date_input("结束日期", value=pd.to_datetime("2026-07-30"))
    
    run_btn = st.button("🔍 开始分析", type="primary", use_container_width=True)

# ===================== 主界面结果展示 =====================
if run_btn:
    if len(stock_code) != 6 or not stock_code.isdigit():
        st.error("❌ 请输入正确的6位股票代码")
    elif start_date >= end_date:
        st.error("❌ 结束日期必须晚于开始日期")
    else:
        with st.spinner("正在获取行情数据并计算..."):
            detail, err = calc_quant_score(stock_code, start_date, end_date)
        
        if err:
            st.error(f"❌ {err}")
        else:
            model = EVAL_MODEL[stock_type]
            score = detail["综合量化强度评分"]
            
            # 匹配操作指引
            if score >= 60:
                op = model["op_guide"]["high"]
            elif score >= 40:
                op = model["op_guide"]["mid"]
            else:
                op = model["op_guide"]["low"]
            
            # 顶部核心指标
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("综合量化强度评分", f"{score} 分", detail["量化等级"])
            col_b.metric("分析周期", f"{detail['分析天数']} 个交易日")
            col_c.metric("区间涨跌幅", detail["区间涨跌幅"])
            
            st.divider()
            
            # 分项指标
            st.subheader("📈 分项量化指标明细")
            score_df = pd.DataFrame({
                "指标名称": ["成交量均匀度", "换手率稳定性", "价格平滑度", "振幅稳定性", "量价相关性"],
                "得分": [
                    detail["成交量均匀度得分"],
                    detail["换手率稳定性得分"],
                    detail["价格平滑度得分"],
                    detail["振幅稳定性得分"],
                    detail["量价相关性得分"]
                ],
                "满分": [25, 20, 20, 20, 15]
            })
            st.dataframe(score_df, use_container_width=True, hide_index=True)
            
            st.divider()
            
            # 结论与指引
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.subheader("🎯 核心结论")
                st.info(f"**量化交易等级：{detail['量化等级']}**\n\n{detail['等级说明']}")
            
            with col_right:
                st.subheader("🧠 评估模型逻辑")
                st.caption(model["logic"])
            
            st.divider()
            st.subheader("📌 短线操作指引")
            st.success(op)
            
            st.caption("⚠️ 以上仅为量价特征分析与模型推演，不构成投资建议，需结合消息面、基本面综合判断")
else:
    st.info("👈 请在左侧设置参数，点击「开始分析」即可获取结果")
