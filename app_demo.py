import os
import json
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import load_credit_data, FEATURE_NAMES
from config import (
    OUTPUT_DIR, DEFAULT_PARAMS, SEARCH_SPACE,
    MAX_CV_RUNTIME_SEC, MAX_OVERFIT_GAP, MAX_MODEL_SIZE_MB,
    REVIEW_COST_VND, PREVENTION_RATE
)
from objective import evaluate_on_holdout_test

# Tỷ giá quy đổi giữa dữ liệu gốc UCI (NT$) và đơn vị VNĐ trên giao diện
VND_PER_NTD = 800


# ==============================================================================
# 1. HÀM ĐỊNH DẠNG TIỀN TỆ VNĐ (DẤU CHẤM NGĂN CÁCH HÀNG NGHÌN) & HIỆU CHỈNH XÁC SUẤT
# ==============================================================================
def format_vnd(amount: float) -> str:
    return f"{int(round(amount)):,}".replace(",", ".")


def format_vnd_signed(amount: float) -> str:
    val = int(round(amount))
    if val > 0:
        return f"+{format_vnd(val)}"
    if val < 0:
        return f"-{format_vnd(abs(val))}"
    return "0"


def parse_vnd(text: str, default: int = 0) -> int:
    digits = "".join(ch for ch in str(text) if ch.isdigit())
    return int(digits) if digits else default


def sync_vnd_input(key: str, min_val: int, max_val: int, default_val: int):
    val = parse_vnd(st.session_state.get(key, ""), default_val)
    val = max(min_val, min(max_val, val))
    st.session_state[key] = format_vnd(val)


def calibrate_weighted_probability(prob_raw: float, scale_pos_weight: float) -> float:
    """
    Hiệu chỉnh xác suất đầu ra khi XGBoost dùng scale_pos_weight > 1
    để thu được xác suất vỡ nợ thực tế chính xác theo định lý Bayes.
    """
    w = max(1e-6, float(scale_pos_weight))
    if abs(w - 1.0) < 1e-6:
        return float(prob_raw)
    p = float(np.clip(prob_raw, 1e-7, 1.0 - 1e-7))
    return float(p / (p + w * (1.0 - p)))


def predict_probability_safe(model, scaled_df: pd.DataFrame, scale_pos_weight: float) -> float:
    model_input = scaled_df if hasattr(model, "feature_names_in_") else scaled_df.values
    raw_prob = float(model.predict_proba(model_input)[0, 1])
    return calibrate_weighted_probability(raw_prob, scale_pos_weight)


# ==============================================================================
# 2. CẤU HÌNH TRANG & CSS GIAO DIỆN NỀN SÁNG TỐI GIẢN (KHÔNG ICON)
# ==============================================================================
st.set_page_config(
    page_title="Hệ thống Tối ưu hóa Siêu tham số XGBoost",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    [data-testid="stHeader"] {
        background-color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    h1, h2, h3, h4, h5, p, span, label {
        color: #0F172A;
    }

    /* Thanh điều hướng bên trái */
    [data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 12px 16px !important;
        border-radius: 10px !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        margin-bottom: 4px !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: #F8FAFC !important;
        color: #334155 !important;
        border: 1px solid #E2E8F0 !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: #EFF6FF !important;
        color: #1D4ED8 !important;
        border-color: #BFDBFE !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        border: 1px solid #1D4ED8 !important;
        box-shadow: 0 2px 6px rgba(29, 78, 216, 0.25) !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
    }

    /* Tiêu đề chính */
    .header-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 6px solid #1D4ED8;
        border-radius: 12px;
        padding: 20px 26px;
        margin-bottom: 22px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .header-kicker {
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #1D4ED8 !important;
        margin-bottom: 4px;
    }
    .header-title {
        font-size: 23px;
        font-weight: 800;
        color: #0F172A !important;
        margin: 0 0 6px 0;
        line-height: 1.3;
    }
    .header-sub {
        font-size: 14px;
        color: #475569 !important;
        margin: 0;
    }

    /* Thẻ nội dung */
    .panel-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px 22px;
        margin-bottom: 16px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .panel-title {
        font-size: 15px;
        font-weight: 700;
        color: #0F172A !important;
        margin-bottom: 6px;
    }
    .panel-text {
        font-size: 14px;
        color: #475569 !important;
        line-height: 1.55;
        margin: 0;
    }

    /* Thẻ KPI */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1D4ED8;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #64748B !important;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 24px;
        font-weight: 800;
        color: #0F172A !important;
        margin-bottom: 6px;
    }

    /* Nhãn phân loại rủi ro */
    .tag-blue {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8 !important;
        border: 1px solid #BFDBFE;
        font-size: 12px;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 6px;
    }
    .tag-green {
        display: inline-block;
        background-color: #F0FDF4;
        color: #15803D !important;
        border: 1px solid #BBF7D0;
        font-size: 12px;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 6px;
    }
    .tag-red {
        display: inline-block;
        background-color: #FEF2F2;
        color: #B91C1C !important;
        border: 1px solid #FECACA;
        font-size: 12px;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 6px;
    }
    .tag-amber {
        display: inline-block;
        background-color: #FFFBEB;
        color: #B45309 !important;
        border: 1px solid #FDE68A;
        font-size: 12px;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 6px;
    }

    /* Tab con */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E2E8F0;
        padding: 5px;
        border-radius: 10px;
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        color: #334155 !important;
        background-color: transparent !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08) !important;
    }

    /* Thanh đo xác suất vỡ nợ */
    .progress-track {
        width: 100%;
        height: 12px;
        background-color: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin: 12px 0 10px 0;
    }
    .progress-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Dải tóm tắt chỉ số hồ sơ */
    .summary-strip {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 12px 18px;
        margin-top: 8px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 16px;
        font-size: 14px;
        color: #1E293B;
    }

    /* Khung biểu đồ */
    .chart-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
    }
    .chart-caption {
        font-size: 14px;
        font-weight: 700;
        color: #1E293B !important;
        margin-bottom: 10px;
    }

    /* Tiêu đề nhóm nhập liệu */
    .section-label {
        font-size: 13px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #1D4ED8 !important;
        margin-bottom: 10px;
        padding-bottom: 6px;
        border-bottom: 1px solid #E2E8F0;
    }

    /* Làm rõ ô nhập số tiền */
    div[data-testid="stTextInput"] input {
        font-size: 16px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        background-color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 3. BỘ NHỚ ĐỆM MÔ HÌNH (HUẤN LUYỆN TRÊN TOÀN BỘ 30.000 MẪU ĐỂ CHÍNH XÁC NHẤT)
# ==============================================================================
@st.cache_resource(show_spinner="Đang tải toàn bộ 30.000 hồ sơ UCI và huấn luyện mô hình chuẩn...")
def load_demo_models():
    data_tuple = load_credit_data(sample_size=None)
    X_dev, X_test, y_dev, y_test, scaler = data_tuple[:5]

    runs_path = os.path.join(OUTPUT_DIR, "seed_runs_summary.csv")
    if os.path.exists(runs_path):
        df_runs = pd.read_csv(runs_path)
        tpe_sub = df_runs[df_runs["algorithm"] == "TPE_Optuna"].sort_values("best_val_pr_auc", ascending=False)
        best_tpe_params = json.loads(tpe_sub.iloc[0]["best_params_json"]) if len(tpe_sub) > 0 else DEFAULT_PARAMS
    else:
        best_tpe_params = {
            "n_estimators": 160, "max_depth": 4, "learning_rate": 0.05,
            "subsample": 0.85, "colsample_bytree": 0.80, "reg_lambda": 2.0, "scale_pos_weight": 2.2
        }

    res_base = evaluate_on_holdout_test(DEFAULT_PARAMS, X_dev, y_dev, X_test, y_test)
    res_opt = evaluate_on_holdout_test(best_tpe_params, X_dev, y_dev, X_test, y_test)

    # Tính xác suất hiệu chỉnh trên tập Test để đối chiếu Brier Score chính xác
    w_opt = float(best_tpe_params.get("scale_pos_weight", 1.0))
    if "test_probs" in res_opt:
        cal_probs_test = np.array([calibrate_weighted_probability(p, w_opt) for p in res_opt["test_probs"]])
        res_opt["calibrated_brier"] = float(np.mean((cal_probs_test - y_test) ** 2))
    else:
        res_opt["calibrated_brier"] = res_opt["test_brier"]

    return scaler, best_tpe_params, res_base, res_opt


# ==============================================================================
# 4. THANH ĐIỀU HƯỚNG BÊN TRÁI (CHỈ GỒM 3 TAB)
# ==============================================================================
MENU_TABS = [
    "1. Tổng quan & Thiết lập tối ưu",
    "2. Kết quả thực nghiệm & Biểu đồ",
    "3. Mô phỏng"
]

if "active_tab" not in st.session_state:
    st.session_state.active_tab = MENU_TABS[0]


def switch_tab(tab_name: str):
    st.session_state.active_tab = tab_name


with st.sidebar:
    st.markdown(
        '<div style="font-size: 12px; font-weight: 700; text-transform: uppercase; '
        'letter-spacing: 0.8px; color: #64748B; margin-bottom: 12px;">Điều hướng</div>',
        unsafe_allow_html=True
    )
    for tab_label in MENU_TABS:
        is_active = (st.session_state.active_tab == tab_label)
        st.button(
            tab_label,
            key=f"nav_{tab_label}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
            on_click=switch_tab,
            args=(tab_label,)
        )


# ==============================================================================
# 5. TIÊU ĐỀ CHUNG
# ==============================================================================
st.markdown("""
<div class="header-box">
    <div class="header-kicker">Đồ án Môn Nhập môn Tối ưu hóa</div>
    <div class="header-title">Tối ưu hóa Siêu tham số Mô hình XGBoost trong Dự báo Rủi ro Vỡ nợ Thẻ tín dụng</div>
    <div class="header-sub">
        Đối chiếu giữa cấu hình mặc định, tìm kiếm cơ sở (Grid Search, Random Search) và tối ưu hóa nâng cao (TPE Optuna, Thuật toán Di truyền)
    </div>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# TAB 1: TỔNG QUAN & THIẾT LẬP TỐI ƯU
# ==============================================================================
if st.session_state.active_tab == MENU_TABS[0]:
    st.markdown("#### Mục tiêu tối ưu và 3 tiêu chí kiểm soát chất lượng")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="kpi-card" style="border-top-color: #1D4ED8;">
            <div class="kpi-label">Mục tiêu tối ưu</div>
            <div class="kpi-value" style="font-size: 19px; color: #1D4ED8 !important;">Tối đa hóa PR-AUC</div>
            <p class="panel-text">Phát hiện chính xác nhóm khách hàng vỡ nợ (chiếm 22,1%) mà vẫn hạn chế báo động giả.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-card" style="border-top-color: #0284C7;">
            <div class="kpi-label">Ràng buộc 1: Thời gian</div>
            <div class="kpi-value" style="font-size: 19px;">Tối đa {MAX_CV_RUNTIME_SEC:.0f} giây / lượt</div>
            <p class="panel-text">Kiểm soát thời gian đánh giá kiểm định chéo để tối ưu chi phí tính toán khi tìm kiếm.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="kpi-card" style="border-top-color: #D97706;">
            <div class="kpi-label">Ràng buộc 2: Quá khớp</div>
            <div class="kpi-value" style="font-size: 19px;">Chênh lệch <= {MAX_OVERFIT_GAP*100:.0f}%</div>
            <p class="panel-text">Khống chế độ lệch điểm giữa tập huấn luyện và tập kiểm định để đảm bảo khả năng tổng quát.</p>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="kpi-card" style="border-top-color: #059669;">
            <div class="kpi-label">Ràng buộc 3: Triển khai</div>
            <div class="kpi-value" style="font-size: 19px;">Tối đa {MAX_MODEL_SIZE_MB:.0f} MB / mô hình</div>
            <p class="panel-text">Đảm bảo mô hình gọn nhẹ, tốc độ phản hồi nhanh khi đưa vào hệ thống ngân hàng thực tế.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        st.markdown("#### Không gian 7 siêu tham số XGBoost đưa vào tối ưu")
        param_desc = {
            "n_estimators": "Số lượng cây quyết định trong mô hình",
            "max_depth": "Độ sâu tối đa của mỗi cây quyết định",
            "learning_rate": "Tốc độ học (bước cập nhật trọng số sau mỗi cây)",
            "subsample": "Tỷ lệ lấy mẫu dữ liệu huấn luyện cho mỗi cây",
            "colsample_bytree": "Tỷ lệ lấy mẫu đặc trưng đầu vào cho mỗi cây",
            "reg_lambda": "Hệ số điều chuẩn giúp giảm hiện tượng quá khớp",
            "scale_pos_weight": "Trọng số cân bằng giúp tăng độ nhạy với nhóm vỡ nợ",
        }
        var_rows = []
        for k, (low, high) in SEARCH_SPACE.items():
            var_rows.append({
                "Siêu tham số": k,
                "Vai trò trong mô hình": param_desc.get(k, ""),
                "Khoảng tìm kiếm": f"{low} đến {high}",
                "Giá trị mặc định": DEFAULT_PARAMS[k],
            })
        st.dataframe(pd.DataFrame(var_rows), use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("#### Các phương pháp tham gia đối sánh")
        st.markdown("""
        <div class="panel-card">
            <div class="panel-title">1. Default XGBoost (Mốc tham chiếu ban đầu)</div>
            <p class="panel-text">Giữ nguyên cấu hình mặc định của thư viện để đo lường trực tiếp mức cải thiện sau khi tối ưu hóa.</p>
        </div>
        <div class="panel-card">
            <div class="panel-title">2. Grid Search & 3. Random Search (Nhóm cơ sở)</div>
            <p class="panel-text">Dò tìm trên lưới điểm cố định và lấy mẫu ngẫu nhiên trong cùng ngân sách số lần đánh giá.</p>
        </div>
        <div class="panel-card">
            <div class="panel-title">4. TPE Optuna & 5. Genetic Algorithm (Phương pháp chính)</div>
            <p class="panel-text">Tìm kiếm thông minh dựa trên phân phối xác suất lịch sử (TPE) và tiến hóa quần thể (GA) để hội tụ nhanh về nghiệm tối ưu.</p>
        </div>
        """, unsafe_allow_html=True)

    eda_path = os.path.join(OUTPUT_DIR, "eda_summary.csv")
    if os.path.exists(eda_path):
        with st.expander("Xem bảng thống kê mô tả 23 đặc trưng của tập dữ liệu UCI_Credit_Card.csv"):
            df_eda = pd.read_csv(eda_path)
            st.dataframe(df_eda.style.format(precision=2), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 2: KẾT QUẢ THỰC NGHIỆM & BIỂU ĐỒ
# ==============================================================================
elif st.session_state.active_tab == MENU_TABS[1]:
    report_path = os.path.join(OUTPUT_DIR, "final_report_table.csv")
    trials_path = os.path.join(OUTPUT_DIR, "trials_history.csv")

    if not os.path.exists(report_path):
        st.warning("Chưa tìm thấy dữ liệu kết quả thực nghiệm. Vui lòng chạy lệnh `python run_experiments.py` trước.")
    else:
        df_report = pd.read_csv(report_path)
        df_trials = pd.read_csv(trials_path)

        best_row = df_report.sort_values("Val_PR_AUC_Mean", ascending=False).iloc[0]
        base_matches = df_report[df_report["Algorithm"] == "Default_XGB"]
        base_row = base_matches.iloc[0] if len(base_matches) > 0 else df_report.iloc[0]

        gain_prauc = (best_row["Test_PR_AUC_Mean"] - base_row["Test_PR_AUC_Mean"]) * 100
        gain_vnd = best_row["Net_Benefit_M_VND"] - base_row["Net_Benefit_M_VND"]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Phương pháp tối ưu nhất</div>
                <div class="kpi-value" style="color: #1D4ED8 !important;">{best_row['Algorithm']}</div>
                <span class="tag-blue">Lựa chọn khách quan trên Validation</span>
            </div>
            """, unsafe_allow_html=True)
        with k2:
            val_display = (
                best_row["Val_PR_AUC_Mean_Std"]
                if "Val_PR_AUC_Mean_Std" in df_report.columns
                else f"{best_row['Val_PR_AUC_Mean']:.4f} +/- {best_row.get('Val_PR_AUC_Std', 0):.4f}"
            )
            st.markdown(f"""
            <div class="kpi-card" style="border-top-color: #0284C7;">
                <div class="kpi-label">Validation PR-AUC (Trung bình)</div>
                <div class="kpi-value">{val_display}</div>
                <span class="tag-blue">Tỷ lệ hợp lệ: {best_row['Feasibility_Rate_%']:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)
        with k3:
            st.markdown(f"""
            <div class="kpi-card" style="border-top-color: #059669;">
                <div class="kpi-label">Hold-out Test PR-AUC</div>
                <div class="kpi-value">{best_row['Test_PR_AUC_Mean']:.4f}</div>
                <span class="tag-green">{gain_prauc:+.2f}% so với Default XGB</span>
            </div>
            """, unsafe_allow_html=True)
        with k4:
            net_ben_str = f"{best_row['Net_Benefit_M_VND']:,.1f}".replace(",", ".")
            gain_vnd_str = f"{gain_vnd:+,.1f}".replace(",", ".")
            st.markdown(f"""
            <div class="kpi-card" style="border-top-color: #D97706;">
                <div class="kpi-label">Lợi ích kinh doanh ròng</div>
                <div class="kpi-value">{net_ben_str} Tr. VNĐ</div>
                <span class="tag-green">{gain_vnd_str} Tr. VNĐ so với Baseline</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        sub_table, sub_charts, sub_logs = st.tabs([
            "Bảng tổng hợp chỉ số",
            "Biểu đồ phân tích trực quan",
            "Nhật ký chạy chi tiết (Logs)"
        ])

        with sub_table:
            st.markdown("#### Bảng đối sánh toàn diện các phương pháp (Trung bình qua các Seeds)")
            display_cols = [
                c for c in [
                    "Algorithm", "Val_PR_AUC_Mean_Std", "Test_PR_AUC_Mean",
                    "Test_Brier_Mean", "Test_Recall@20%_Mean", "Feasibility_Rate_%",
                    "Runtime_Sec_Mean", "Model_Size_MB", "Net_Benefit_M_VND"
                ] if c in df_report.columns
            ]
            rename_vn = {
                "Algorithm": "Phương pháp",
                "Val_PR_AUC_Mean_Std": "Val PR-AUC (TB +/- ĐLC)",
                "Test_PR_AUC_Mean": "Test PR-AUC",
                "Test_Brier_Mean": "Brier Score (Thấp tốt)",
                "Test_Recall@20%_Mean": "Recall@20%",
                "Feasibility_Rate_%": "Tỷ lệ hợp lệ (%)",
                "Runtime_Sec_Mean": "Thời gian chạy (giây)",
                "Model_Size_MB": "Dung lượng (MB)",
                "Net_Benefit_M_VND": "Lợi ích ròng (Triệu VNĐ)",
            }
            df_show = df_report[display_cols].rename(columns=rename_vn)
            st.dataframe(df_show, use_container_width=True, hide_index=True)

            with st.expander("Xem toàn bộ bảng dữ liệu đầy đủ (final_report_table.csv)"):
                st.dataframe(df_report, use_container_width=True, hide_index=True)

        with sub_charts:
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                p1 = os.path.join(OUTPUT_DIR, "1_convergence_curve.png")
                if os.path.exists(p1):
                    st.markdown('<div class="chart-box"><div class="chart-caption">Biểu đồ 1: Đường cong hội tụ chất lượng nghiệm qua từng lần thử</div>', unsafe_allow_html=True)
                    st.image(p1, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
            with r1c2:
                p2 = os.path.join(OUTPUT_DIR, "2_stability_boxplot.png")
                if os.path.exists(p2):
                    st.markdown('<div class="chart-box"><div class="chart-caption">Biểu đồ 2: Độ ổn định phân phối nghiệm qua các Seeds (Boxplot)</div>', unsafe_allow_html=True)
                    st.image(p2, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                p3 = os.path.join(OUTPUT_DIR, "3_business_net_benefit.png")
                if os.path.exists(p3):
                    st.markdown('<div class="chart-box"><div class="chart-caption">Biểu đồ 3: Lợi ích kinh doanh ròng trên tập kiểm thử (Triệu VNĐ)</div>', unsafe_allow_html=True)
                    st.image(p3, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
            with r2c2:
                p5 = os.path.join(OUTPUT_DIR, "5_constraint_tradeoff.png")
                if os.path.exists(p5):
                    st.markdown('<div class="chart-box"><div class="chart-caption">Biểu đồ 4: Đánh đổi giữa chất lượng nghiệm và ràng buộc chống quá khớp</div>', unsafe_allow_html=True)
                    st.image(p5, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

            p4 = os.path.join(OUTPUT_DIR, "4_scalability_plot.png")
            if os.path.exists(p4):
                _, center_col, _ = st.columns([0.18, 0.64, 0.18])
                with center_col:
                    st.markdown('<div class="chart-box"><div class="chart-caption">Biểu đồ 5: Khả năng mở rộng thời gian và chất lượng theo quy mô dữ liệu</div>', unsafe_allow_html=True)
                    st.image(p4, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

        with sub_logs:
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                selected_alg = st.selectbox("Chọn phương pháp cần tra cứu:", df_trials["algorithm"].unique())
            with col_f2:
                avail_seeds = sorted(df_trials[df_trials["algorithm"] == selected_alg]["seed"].unique())
                selected_seed = st.selectbox("Chọn lượt chạy (Seed):", avail_seeds)

            filtered_df = df_trials[
                (df_trials["algorithm"] == selected_alg) & (df_trials["seed"] == selected_seed)
            ]
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 3: MÔ PHỎNG (NHẬP LIỆU TRỰC TIẾP BẰNG VNĐ CÓ DẤU CHẤM — TÍNH TOÁN CHÍNH XÁC)
# ==============================================================================
elif st.session_state.active_tab == MENU_TABS[2]:
    scaler, best_tpe_params, res_base, res_opt = load_demo_models()

    # Khởi tạo giá trị mặc định ban đầu cho các ô nhập liệu
    defaults = {
        "sim_limit_txt": format_vnd(80_000_000),
        "sim_age": 32,
        "sim_sex": 2,
        "sim_edu": 2,
        "sim_mar": 1,
        "sim_pay0": 0,
        "sim_pay2": 0,
        "sim_pay3": 0,
        "sim_bill1_txt": format_vnd(30_000_000),
        "sim_payamt1_txt": format_vnd(15_000_000),
        "sim_bill2_txt": format_vnd(28_000_000),
        "sim_payamt2_txt": format_vnd(14_000_000),
        "sim_bill3_txt": format_vnd(25_000_000),
        "sim_payamt3_txt": format_vnd(12_000_000),
        "sim_use_detail_history": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">1. Thông tin khách hàng và hạn mức thẻ tín dụng</div>', unsafe_allow_html=True)

    r1_c1, r1_c2, r1_c3, r1_c4, r1_c5 = st.columns([1.6, 1, 1, 1.2, 1.2])
    with r1_c1:
        st.text_input(
            "Hạn mức tín dụng (VNĐ)",
            key="sim_limit_txt",
            on_change=sync_vnd_input,
            args=("sim_limit_txt", 5_000_000, 2_000_000_000, 80_000_000),
            help="Nhập số tiền và nhấn Enter để tự động chèn dấu chấm"
        )
    with r1_c2:
        age = st.number_input("Độ tuổi", min_value=21, max_value=79, step=1, key="sim_age")
    with r1_c3:
        sex = st.selectbox("Giới tính", [1, 2], format_func=lambda x: "Nam" if x == 1 else "Nữ", key="sim_sex")
    with r1_c4:
        edu_map = {1: "Sau đại học", 2: "Đại học", 3: "THPT", 4: "Khác"}
        education = st.selectbox("Trình độ học vấn", [1, 2, 3, 4], format_func=lambda x: edu_map[x], key="sim_edu")
    with r1_c5:
        mar_map = {1: "Đã kết hôn", 2: "Độc thân", 3: "Khác"}
        marriage = st.selectbox("Tình trạng hôn nhân", [1, 2, 3], format_func=lambda x: mar_map[x], key="sim_mar")

    st.markdown('<div class="section-label" style="margin-top: 18px;">2. Lịch sử thanh toán và dư nợ sao kê (Đơn vị: VNĐ)</div>', unsafe_allow_html=True)

    pay_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6]
    pay_labels = {
        -2: "Không phát sinh dư nợ (-2)",
        -1: "Thanh toán đầy đủ trước hạn (-1)",
        0: "Thanh toán quay vòng đúng hạn (0)",
        1: "Trễ hạn 1 tháng (1)",
        2: "Trễ hạn 2 tháng (2)",
        3: "Trễ hạn 3 tháng (3)",
        4: "Trễ hạn 4 tháng (4)",
        5: "Trễ hạn 5 tháng (5)",
        6: "Trễ hạn từ 6 tháng trở lên (6)",
    }

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        pay_0 = st.selectbox("Trạng thái trả nợ tháng gần nhất (Tháng T)", pay_options, format_func=lambda x: pay_labels[x], key="sim_pay0")
        st.text_input(
            "Dư nợ sao kê tháng gần nhất (VNĐ)",
            key="sim_bill1_txt",
            on_change=sync_vnd_input,
            args=("sim_bill1_txt", 0, 2_000_000_000, 30_000_000)
        )
    with r2_c2:
        pay_2 = st.selectbox("Trạng thái trả nợ cách đây 2 tháng (T-1)", pay_options, format_func=lambda x: pay_labels[x], key="sim_pay2")
        st.text_input(
            "Số tiền thực trả tháng gần nhất (VNĐ)",
            key="sim_payamt1_txt",
            on_change=sync_vnd_input,
            args=("sim_payamt1_txt", 0, 2_000_000_000, 15_000_000)
        )
    with r2_c3:
        pay_3 = st.selectbox("Trạng thái trả nợ cách đây 3 tháng (T-2)", pay_options, format_func=lambda x: pay_labels[x], key="sim_pay3")
        use_detail = st.checkbox(
            "Nhập chi tiết dư nợ & thực trả tháng T-1, T-2",
            key="sim_use_detail_history",
            help="Nếu không tích, hệ thống tự nội suy lịch sử các tháng trước dựa theo tháng gần nhất"
        )

    if use_detail:
        st.markdown('<div class="section-label" style="margin-top: 14px;">3. Chi tiết dư nợ & thực trả các kỳ trước (Tùy chọn)</div>', unsafe_allow_html=True)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.text_input(
                "Dư nợ sao kê tháng T-1 (VNĐ)",
                key="sim_bill2_txt",
                on_change=sync_vnd_input,
                args=("sim_bill2_txt", 0, 2_000_000_000, 28_000_000)
            )
        with d2:
            st.text_input(
                "Thực trả tháng T-1 (VNĐ)",
                key="sim_payamt2_txt",
                on_change=sync_vnd_input,
                args=("sim_payamt2_txt", 0, 2_000_000_000, 14_000_000)
            )
        with d3:
            st.text_input(
                "Dư nợ sao kê tháng T-2 (VNĐ)",
                key="sim_bill3_txt",
                on_change=sync_vnd_input,
                args=("sim_bill3_txt", 0, 2_000_000_000, 25_000_000)
            )
        with d4:
            st.text_input(
                "Thực trả tháng T-2 (VNĐ)",
                key="sim_payamt3_txt",
                on_change=sync_vnd_input,
                args=("sim_payamt3_txt", 0, 2_000_000_000, 12_000_000)
            )

    st.markdown('</div>', unsafe_allow_html=True)

    # Trích xuất giá trị số nguyên chính xác từ các ô nhập VNĐ
    limit_vnd = max(5_000_000, parse_vnd(st.session_state.sim_limit_txt, 80_000_000))
    bill1_vnd = parse_vnd(st.session_state.sim_bill1_txt, 0)
    payamt1_vnd = parse_vnd(st.session_state.sim_payamt1_txt, 0)

    if use_detail:
        bill2_vnd = parse_vnd(st.session_state.sim_bill2_txt, bill1_vnd)
        payamt2_vnd = parse_vnd(st.session_state.sim_payamt2_txt, payamt1_vnd)
        bill3_vnd = parse_vnd(st.session_state.sim_bill3_txt, bill2_vnd)
        payamt3_vnd = parse_vnd(st.session_state.sim_payamt3_txt, payamt2_vnd)
    else:
        bill2_vnd = int(bill1_vnd * 0.95)
        bill3_vnd = int(bill1_vnd * 0.90)
        payamt2_vnd = payamt1_vnd
        payamt3_vnd = payamt1_vnd

    # Tóm tắt chỉ số sức khỏe tài chính của hồ sơ đang nhập
    util_ratio = (bill1_vnd / limit_vnd * 100.0) if limit_vnd > 0 else 0.0
    repay_ratio = (payamt1_vnd / bill1_vnd * 100.0) if bill1_vnd > 0 else 100.0
    max_late = max(0, pay_0, pay_2, pay_3)

    st.markdown(f"""
    <div class="summary-strip">
        <div><b>Hạn mức thẻ:</b> {format_vnd(limit_vnd)} VNĐ</div>
        <div><b>Dư nợ kỳ này:</b> {format_vnd(bill1_vnd)} VNĐ</div>
        <div><b>Thực trả kỳ này:</b> {format_vnd(payamt1_vnd)} VNĐ</div>
        <div><b>Tỷ lệ dùng hạn mức:</b> {util_ratio:.1f}%</div>
        <div><b>Tỷ lệ thanh toán / dư nợ:</b> {min(100.0, repay_ratio):.1f}%</div>
        <div><b>Trễ hạn cao nhất:</b> {max_late} tháng</div>
    </div>
    """, unsafe_allow_html=True)

    # Xây dựng chính xác vector 23 đặc trưng chuẩn UCI (quy đổi VNĐ -> NT$)
    raw_vec = np.zeros((1, len(FEATURE_NAMES)))
    raw_vec[0, 0] = limit_vnd / VND_PER_NTD
    raw_vec[0, 1] = sex
    raw_vec[0, 2] = education
    raw_vec[0, 3] = marriage
    raw_vec[0, 4] = age

    # Trạng thái trả nợ 6 tháng (PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6)
    raw_vec[0, 5] = pay_0
    raw_vec[0, 6] = pay_2
    raw_vec[0, 7] = pay_3
    raw_vec[0, 8:11] = pay_3

    # Dư nợ sao kê 6 tháng (BILL_AMT1 -> BILL_AMT6)
    raw_vec[0, 11] = bill1_vnd / VND_PER_NTD
    raw_vec[0, 12] = bill2_vnd / VND_PER_NTD
    raw_vec[0, 13] = bill3_vnd / VND_PER_NTD
    raw_vec[0, 14] = (bill3_vnd * 0.95) / VND_PER_NTD
    raw_vec[0, 15] = (bill3_vnd * 0.90) / VND_PER_NTD
    raw_vec[0, 16] = (bill3_vnd * 0.85) / VND_PER_NTD

    # Số tiền thực trả 6 tháng (PAY_AMT1 -> PAY_AMT6)
    raw_vec[0, 17] = payamt1_vnd / VND_PER_NTD
    raw_vec[0, 18] = payamt2_vnd / VND_PER_NTD
    raw_vec[0, 19] = payamt3_vnd / VND_PER_NTD
    raw_vec[0, 20:23] = payamt3_vnd / VND_PER_NTD

    raw_df = pd.DataFrame(raw_vec, columns=FEATURE_NAMES)
    scaled_df = pd.DataFrame(scaler.transform(raw_df), columns=FEATURE_NAMES)

    # Dự báo và hiệu chỉnh xác suất chuẩn Bayes cho cả 2 mô hình
    w_base = float(DEFAULT_PARAMS.get("scale_pos_weight", 1.0))
    w_opt = float(best_tpe_params.get("scale_pos_weight", 1.0))

    prob_base = predict_probability_safe(res_base["model"], scaled_df, w_base)
    prob_opt = predict_probability_safe(res_opt["model"], scaled_df, w_opt)

    # Tính toán chi phí & tổn thất kinh doanh sát theo dư nợ thực tế của khách hàng
    ead_vnd = bill1_vnd if bill1_vnd > 0 else int(limit_vnd * 0.10)
    expected_loss_vnd = prob_opt * ead_vnd
    prevented_loss_vnd = expected_loss_vnd * PREVENTION_RATE
    net_saving_vnd = prevented_loss_vnd - REVIEW_COST_VND

    def risk_meta(p):
        if p >= 0.45:
            return "#DC2626", "MỨC RỦI RO CAO", "tag-red"
        if p >= 0.22:
            return "#D97706", "MỨC RỦI RO TRUNG BÌNH", "tag-amber"
        return "#059669", "MỨC RỦI RO THẤP", "tag-green"

    st.markdown("#### Kết quả chấm điểm rủi ro đối chiếu trực tiếp")
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        c_base, lbl_base, tag_base = risk_meta(prob_base)
        st.markdown(f"""
        <div class="panel-card" style="border-top: 4px solid #64748B;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="kpi-label" style="margin: 0;">Mô hình Mặc định (Default XGBoost)</div>
                <span class="{tag_base}">{lbl_base}</span>
            </div>
            <div class="kpi-value" style="margin-top: 10px; color: {c_base} !important;">
                {prob_base*100:.2f}% <span style="font-size: 14px; color: #64748B; font-weight: 500;">xác suất vỡ nợ</span>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width: {min(100, prob_base*100):.1f}%; background-color: {c_base};"></div>
            </div>
            <p class="panel-text">Độ chính xác tập Test: PR-AUC = <b>{res_base['test_pr_auc']:.4f}</b> | Brier Score = <b>{res_base['test_brier']:.4f}</b></p>
        </div>
        """, unsafe_allow_html=True)

    with r_col2:
        c_opt, lbl_opt, tag_opt = risk_meta(prob_opt)
        diff_pct = (prob_opt - prob_base) * 100
        brier_opt = res_opt.get("calibrated_brier", res_opt["test_brier"])
        st.markdown(f"""
        <div class="panel-card" style="border-top: 4px solid #1D4ED8; background-color: #FAFDFE;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="kpi-label" style="margin: 0; color: #1D4ED8 !important;">Mô hình Đã tối ưu (TPE Optuna XGBoost)</div>
                <span class="{tag_opt}">{lbl_opt}</span>
            </div>
            <div class="kpi-value" style="margin-top: 10px; color: {c_opt} !important;">
                {prob_opt*100:.2f}% <span style="font-size: 14px; color: #1D4ED8; font-weight: 600;">({diff_pct:+.2f}% so với mặc định)</span>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width: {min(100, prob_opt*100):.1f}%; background-color: {c_opt};"></div>
            </div>
            <p class="panel-text">Độ chính xác tập Test: PR-AUC = <b>{res_opt['test_pr_auc']:.4f}</b> | Brier Score = <b>{brier_opt:.4f}</b></p>
        </div>
        """, unsafe_allow_html=True)

    # Phân tầng quyết định nghiệp vụ 3 mức sát thực tế ngân hàng
    if prob_opt >= 0.45:
        bg_box, border_box, title_color = "#FEF2F2", "#DC2626", "#991B1B"
        decision_heading = "KHUYẾN NGHỊ NGHIỆP VỤ: CẢNH BÁO RỦI RO CAO — CHUYỂN THẨM ĐỊNH & KIỂM SOÁT HẠN MỨC NGAY"
        decision_note = (
            "Xác suất vỡ nợ vượt ngưỡng cảnh báo cao (>= 45%). Cần đưa hồ sơ vào danh sách thu hồi nợ sớm, "
            "liên hệ xác minh nguồn trả nợ hoặc tạm thời điều chỉnh giảm hạn mức thẻ."
        )
    elif prob_opt >= 0.22:
        bg_box, border_box, title_color = "#FFFBEB", "#D97706", "#92400E"
        decision_heading = "KHUYẾN NGHỊ NGHIỆP VỤ: CẦN THEO DÕI — GỬI NHẮC THANH TOÁN SỚM & RÀ SOÁT HỒ SƠ"
        decision_note = (
            "Xác suất vỡ nợ cao hơn mức trung bình toàn danh mục (22% - 45%). Nên kích hoạt nhắc thanh toán tự động "
            "và theo dõi biến động dư nợ kỳ tiếp theo; cân nhắc thẩm định thủ công nếu dư nợ lớn."
        )
    else:
        bg_box, border_box, title_color = "#F0FDF4", "#059669", "#166534"
        decision_heading = "KHUYẾN NGHỊ NGHIỆP VỤ: HỒ SƠ AN TOÀN — PHÊ DUYỆT / DUY TRÌ HẠN MỨC TỰ ĐỘNG"
        decision_note = (
            "Xác suất vỡ nợ thấp hơn ngưỡng rủi ro trung bình (< 22%). Không cần can thiệp thủ công nhằm tiết kiệm "
            "chi phí vận hành và tránh ảnh hưởng đến trải nghiệm của khách hàng tốt."
        )

    st.markdown(f"""
    <div style="background-color: {bg_box}; border: 1.5px solid {border_box}; border-radius: 12px; padding: 20px 24px; margin-top: 4px;">
        <div style="font-size: 16px; font-weight: 800; color: {title_color} !important; margin-bottom: 4px;">
            {decision_heading}
        </div>
        <div style="font-size: 13px; color: #334155; margin-bottom: 14px; line-height: 1.5;">
            {decision_note}
        </div>
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px 18px;">
            <div>
                <div style="font-size: 11px; color: #64748B; font-weight: 700; text-transform: uppercase;">Dư nợ chịu rủi ro</div>
                <div style="font-size: 17px; font-weight: 800; color: #0F172A; margin-top: 4px;">{format_vnd(ead_vnd)} VNĐ</div>
            </div>
            <div>
                <div style="font-size: 11px; color: #64748B; font-weight: 700; text-transform: uppercase;">Tổn thất rủi ro dự kiến</div>
                <div style="font-size: 17px; font-weight: 800; color: #0F172A; margin-top: 4px;">{format_vnd(expected_loss_vnd)} VNĐ</div>
            </div>
            <div>
                <div style="font-size: 11px; color: #64748B; font-weight: 700; text-transform: uppercase;">Chi phí thẩm định hồ sơ</div>
                <div style="font-size: 17px; font-weight: 800; color: #0F172A; margin-top: 4px;">{format_vnd(REVIEW_COST_VND)} VNĐ</div>
            </div>
            <div>
                <div style="font-size: 11px; color: #64748B; font-weight: 700; text-transform: uppercase;">Lợi ích ròng nếu can thiệp</div>
                <div style="font-size: 17px; font-weight: 800; color: {title_color}; margin-top: 4px;">{format_vnd_signed(net_saving_vnd)} VNĐ</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("So sánh chi tiết bộ siêu tham số đang sử dụng (Default XGBoost vs TPE Optuna)"):
        compare_params = pd.DataFrame([
            {"Cấu hình": "Default XGBoost (Mặc định)", **DEFAULT_PARAMS},
            {"Cấu hình": "TPE Optuna (Tối ưu nhất)", **best_tpe_params}
        ])
        st.dataframe(compare_params, use_container_width=True, hide_index=True)