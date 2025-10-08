# python.py
import streamlit as st
import pandas as pd
import numpy as np
import json
from google import genai
from google.genai.errors import APIError

# --- CẤU HÌNH TRANG STREAMLIT ---
st.set_page_config(
    page_title="App Đánh giá Phương án Đầu tư",
    layout="wide"
)

st.title("💰 Ứng dụng Đánh giá Hiệu quả Dự án Đầu tư")
st.caption("Dán nội dung Phương án Kinh doanh (từ file Word) vào ô bên dưới để AI tự động trích xuất tham số và tính toán.")

# --- KHỞI TẠO STATE (Lưu trữ dữ liệu qua các lần tương tác) ---
if 'params' not in st.session_state:
    st.session_state['params'] = None
if 'cf_df' not in st.session_state:
    st.session_state['cf_df'] = None
if 'metrics' not in st.session_state:
    st.session_state['metrics'] = None

# Lấy API Key từ Streamlit Secrets
API_KEY = st.secrets.get("GEMINI_API_KEY")

# --- HÀM 1: TRÍCH XUẤT THAM SỐ TỪ VĂN BẢN SỬ DỤNG GEMINI (JSON Structured Output) ---
def extract_financial_params(project_text, api_key):
    """Sử dụng Gemini để trích xuất 6 tham số tài chính cốt lõi dưới dạng JSON."""
    if not api_key:
        st.error("Lỗi: Không tìm thấy Khóa API. Vui lòng cấu hình Khóa 'GEMINI_API_KEY' trong Streamlit Secrets.")
        return None
    
    try:
        client = genai.Client(api_key=api_key)
        model_name = 'gemini-2.5-flash' 

        # Định nghĩa Schema JSON bắt buộc
        response_schema = {
            "type": "OBJECT",
            "properties": {
                "vốn_đầu_tư": {"type": "NUMBER", "description": "Tổng vốn đầu tư ban đầu (I0)."},
                "dòng_đời_dự_án": {"type": "INTEGER", "description": "Số năm hoạt động của dự án (N)."},
                "doanh_thu_hàng_năm": {"type": "NUMBER", "description": "Doanh thu hàng năm (R)."},
                "chi_phí_hàng_năm": {"type": "NUMBER", "description": "Chi phí hoạt động hàng năm (C)."},
                "wacc": {"type": "NUMBER", "description": "Chi phí vốn bình quân (WACC), dưới dạng thập phân (ví dụ 0.13 cho 13%)."},
                "thuế_suất": {"type": "NUMBER", "description": "Thuế suất thu nhập doanh nghiệp (t), dưới dạng thập phân (ví dụ 0.2 cho 20%)."}
            },
            "required": ["vốn_đầu_tư", "dòng_đời_dự_án", "doanh_thu_hàng_năm", "chi_phí_hàng_năm", "wacc", "thuế_suất"]
        }

        system_prompt = "Bạn là chuyên gia trích xuất dữ liệu tài chính. Hãy đọc kỹ văn bản, trích xuất chính xác 6 chỉ số: Vốn đầu tư, Dòng đời dự án (năm), Doanh thu hàng năm, Chi phí hàng năm, WACC, và Thuế suất. Chuyển đổi tất cả các giá trị tỷ (tỷ VND) về đơn vị VND cơ bản và đưa ra kết quả DUY NHẤT dưới dạng JSON theo schema đã định nghĩa. WACC và Thuế suất phải là giá trị thập phân (ví dụ: 15% là 0.15)."
        
        prompt = f"Trích xuất các tham số tài chính từ văn bản sau:\n\n---\n{project_text}\n---"

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=response_schema
            )
        )
        
        # Xử lý kết quả JSON
        json_result = json.loads(response.text)
        return json_result

    except APIError as e:
        st.error(f"Lỗi gọi Gemini API: {e}. Vui lòng kiểm tra Khóa API và giới hạn sử dụng.")
        return None
    except json.JSONDecodeError:
        st.error("Lỗi phân tích JSON từ AI. Vui lòng kiểm tra lại nội dung đầu vào.")
        return None
    except Exception as e:
        st.error(f"Đã xảy ra lỗi không xác định trong quá trình trích xuất: {e}")
        return None

# --- HÀM 2: TÍNH TOÁN CÁC CHỈ SỐ VÀ DÒNG TIỀN (CF, NPV, IRR, PP, DPP) ---
def calculate_project_metrics(params):
    """Tính toán dòng tiền và các chỉ số hiệu quả đầu tư."""
    
    # Đảm bảo các tham số có đơn vị nhất quán (VND) và thập phân
    try:
        I0 = params['vốn_đầu_tư']
        N = params['dòng_đời_dự_án']
        R = params['doanh_thu_hàng_năm']
        C = params['chi_phí_hàng_năm']
        r = params['wacc']
        t = params['thuế_suất']
    except (KeyError, TypeError):
        st.error("Lỗi: Các tham số đầu vào bị thiếu hoặc không đúng định dạng.")
        return None, None

    # Tính toán Dòng tiền thuần hàng năm (CFt)
    # Lợi nhuận trước thuế (EBIT) = R - C
    EBIT = R - C
    
    # Lợi nhuận sau thuế (EAT) = EBIT * (1 - t)
    EAT = EBIT * (1 - t)
    
    # Dòng tiền thuần (Giả định không có khấu hao, CF = EAT)
    CF_t = EAT
    
    # 2. Xây dựng Bảng Dòng tiền (Cash Flow Table)
    years = list(range(0, N + 1))
    
    # Dòng tiền ròng (Net Cash Flow)
    net_cf = [-I0] + [CF_t] * N
    
    # Dòng tiền chiết khấu (Discounted Cash Flow)
    dcf = [-I0] + [CF_t / ((1 + r) ** y) for y in range(1, N + 1)]
    
    cf_data = {
        'Năm': years,
        'Dòng tiền Ròng (VND)': net_cf,
        'Hệ số Chiết khấu (r=13%)': [1.0] + [1 / ((1 + r) ** y) for y in range(1, N + 1)],
        'Dòng tiền Chiết khấu (VND)': dcf,
    }
    cf_df = pd.DataFrame(cf_data)
    
    # 3. Tính toán các Chỉ số Hiệu quả
    
    # NPV (Net Present Value) - numpy.npv yêu cầu tỷ lệ chiết khấu và danh sách CF
    # Lưu ý: numpy.npv dùng WACC để chiết khấu toàn bộ dòng tiền, bao gồm CF0.
    npv_value = np.npv(r, net_cf)
    
    # IRR (Internal Rate of Return)
    # Nếu tất cả CF sau I0 đều âm hoặc bằng 0, IRR không tồn tại/vô nghĩa.
    try:
        irr_value = np.irr(net_cf)
    except ValueError:
        irr_value = np.nan # Not a Number

    # Payback Period (PP) và Discounted Payback Period (DPP)
    
    # PP
    cumulative_cf = 0
    pp = float('inf')
    for i in range(1, N + 1):
        cumulative_cf += net_cf[i]
        if cumulative_cf >= I0:
            remaining_i0 = I0 - (cumulative_cf - net_cf[i])
            pp = (i - 1) + (remaining_i0 / net_cf[i])
            break
            
    # DPP
    cumulative_dcf = 0
    dpp = float('inf')
    for i in range(1, N + 1):
        cumulative_dcf += dcf[i]
        if cumulative_dcf >= I0:
            remaining_i0 = I0 - (cumulative_dcf - dcf[i])
            dpp = (i - 1) + (remaining_i0 / dcf[i])
            break
            
    metrics = {
        'NPV (Giá trị hiện tại ròng)': npv_value,
        'IRR (Tỷ suất sinh lời nội bộ)': irr_value,
        'PP (Thời gian hoàn vốn)': pp,
        'DPP (Thời gian hoàn vốn chiết khấu)': dpp,
        'Lợi nhuận sau thuế hàng năm': CF_t
    }
    
    return cf_df, metrics

# --- HÀM 3: PHÂN TÍCH CÁC CHỈ SỐ HIỆU QUẢ BẰNG GEMINI ---
def get_ai_analysis(metrics_data, params_data, api_key):
    """Gửi các chỉ số và tham số cho Gemini để nhận nhận xét và khuyến nghị."""
    
    if not api_key:
        return "Lỗi API: Không tìm thấy Khóa API 'GEMINI_API_KEY'."

    try:
        client = genai.Client(api_key=api_key)
        model_name = 'gemini-2.5-flash' 
        
        # Chuẩn bị dữ liệu cho AI
        metrics_text = "\n".join([f"- {k}: {v:,.2f}" if isinstance(v, (int, float)) and v != float('inf') else f"- {k}: {v}" for k, v in metrics_data.items()])
        params_text = "\n".join([f"- {k}: {v:,.2f}" if isinstance(v, (int, float)) else f"- {k}: {v}" for k, v in params_data.items()])
        
        prompt = f"""
        Bạn là một chuyên gia thẩm định dự án đầu tư và tài chính. Dựa trên các tham số đầu vào và chỉ số hiệu quả đã tính toán sau, hãy đưa ra một nhận xét chuyên sâu và khách quan (khoảng 3-4 đoạn) về tính khả thi của dự án. 
        
        Đánh giá cần tập trung vào:
        1. **Khả thi về NPV/IRR:** So sánh IRR với WACC (tức là {params_data['wacc'] * 100:.2f}%) và đánh giá NPV.
        2. **Tính thanh khoản:** Đánh giá thời gian hoàn vốn (PP và DPP).
        3. **Khuyến nghị:** Nếu dự án không khả thi (NPV<0 hoặc IRR<WACC), hãy đề xuất chiến lược điều chỉnh (ví dụ: cần tăng doanh thu lên mức nào, hoặc giảm chi phí đầu tư).

        ---
        **1. Tham số Đầu vào:**
        {params_text}
        
        **2. Các Chỉ số Hiệu quả Tính toán:**
        {metrics_text}
        ---
        """

        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
        return response.text

    except APIError as e:
        return f"Lỗi gọi Gemini API: Chi tiết: {e}"
    except Exception as e:
        return f"Đã xảy ra lỗi không xác định trong quá trình phân tích AI: {e}"


# ==============================================================================
# --- LAYOUT CHÍNH CỦA APP ---
# ==============================================================================

# 1. KHU VỰC NHẬP DỮ LIỆU
st.header("1. Nhập liệu Phương án Kinh doanh")
project_content = st.text_area(
    "Dán toàn bộ nội dung Phương án Kinh doanh vào đây:",
    height=300,
    placeholder="Ví dụ: 'Dự án này có vốn đầu tư 30 tỷ VND, dòng đời 10 năm. Doanh thu hàng năm là 8 tỷ và chi phí là 2 tỷ. Thuế suất 20%, WACC 13%...'"
)

# Nút Trích xuất và Tính toán
if st.button("Lọc Dữ Liệu & Tính Toán Chỉ Số", type="primary"):
    if project_content:
        with st.spinner('Đang gửi nội dung cho AI để trích xuất tham số...'):
            # Bước 1: Trích xuất tham số
            params = extract_financial_params(project_content, API_KEY)
            
            if params:
                st.session_state['params'] = params
                
                # Bước 2: Tính toán dòng tiền và chỉ số
                with st.spinner('Đang xây dựng dòng tiền và tính toán NPV/IRR/PP...'):
                    cf_df, metrics = calculate_project_metrics(params)
                    st.session_state['cf_df'] = cf_df
                    st.session_state['metrics'] = metrics
            
            # Sau khi hoàn thành, giao diện sẽ được cập nhật nhờ Streamlit rerun

# 2. HIỂN THỊ THAM SỐ TRÍCH XUẤT
if st.session_state['params']:
    st.markdown("---")
    st.header("2. Tham số Tài chính Trích xuất")
    
    col_params = st.columns(3)
    p = st.session_state['params']
    
    col_params[0].metric("Vốn Đầu tư ($I_0$)", f"{p['vốn_đầu_tư']:,.0f} VND")
    col_params[1].metric("Dòng đời Dự án ($N$)", f"{p['dòng_đời_dự_án']} năm")
    col_params[2].metric("WACC ($r$)", f"{p['wacc']*100:.2f}%")
    
    col_params_2 = st.columns(3)
    col_params_2[0].metric("Doanh thu Hàng năm ($R$)", f"{p['doanh_thu_hàng_năm']:,.0f} VND")
    col_params_2[1].metric("Chi phí Hàng năm ($C$)", f"{p['chi_phí_hàng_năm']:,.0f} VND")
    col_params_2[2].metric("Thuế suất ($t$)", f"{p['thuế_suất']*100:.0f}%")

# 3. HIỂN THỊ BẢNG DÒNG TIỀN
if st.session_state['cf_df'] is not None:
    st.markdown("---")
    st.header("3. Bảng Dòng tiền Dự án (Cash Flow)")
    
    cf_df_display = st.session_state['cf_df'].copy()
    
    # Định dạng hiển thị
    st.dataframe(
        cf_df_display.style.format({
            'Dòng tiền Ròng (VND)': '{:,.0f}',
            'Hệ số Chiết khấu (r=13%)': '{:.4f}',
            'Dòng tiền Chiết khấu (VND)': '{:,.0f}',
        }),
        use_container_width=True
    )

# 4. HIỂN THỊ CHỈ SỐ HIỆU QUẢ
if st.session_state['metrics'] is not None:
    st.markdown("---")
    st.header("4. Các Chỉ số Đánh giá Hiệu quả")
    
    m = st.session_state['metrics']
    
    # NPV
    npv_delta = "Tăng" if m['NPV (Giá trị hiện tại ròng)'] > 0 else "Giảm"
    
    col_metrics = st.columns(4)
    col_metrics[0].metric(
        "NPV (Giá trị hiện tại ròng)",
        f"{m['NPV (Giá trị hiện tại ròng)']:,.0f} VND",
        delta="Dự án: KHẢ THI (NPV > 0)" if m['NPV (Giá trị hiện tại ròng)'] > 0 else "Dự án: KHÔNG KHẢ THI (NPV < 0)",
        delta_color="normal" if m['NPV (Giá trị hiện tại ròng)'] > 0 else "inverse"
    )

    # IRR
    irr_display = f"{m['IRR (Tỷ suất sinh lời nội bộ)']*100:.2f}%" if not np.isnan(m['IRR (Tỷ suất sinh lời nội bộ)']) else "Không xác định"
    wacc_compare = st.session_state['params']['wacc']
    irr_delta = f"IRR > WACC ({wacc_compare*100:.2f}%)" if not np.isnan(m['IRR (Tỷ suất sinh lời nội bộ)']) and m['IRR (Tỷ suất sinh lời nội bộ)'] > wacc_compare else f"IRR < WACC ({wacc_compare*100:.2f}%)"
    
    col_metrics[1].metric(
        "IRR (Tỷ suất sinh lời nội bộ)",
        irr_display,
        delta=irr_delta,
        delta_color="normal" if not np.isnan(m['IRR (Tỷ suất sinh lời nội bộ)']) and m['IRR (Tỷ suất sinh lời nội bộ)'] > wacc_compare else "inverse"
    )

    # PP
    pp_display = f"{m['PP (Thời gian hoàn vốn)']:.2f} năm" if m['PP (Thời gian hoàn vốn)'] != float('inf') else "Không hoàn vốn"
    col_metrics[2].metric("PP (Thời gian hoàn vốn)", pp_display)

    # DPP
    dpp_display = f"{m['DPP (Thời gian hoàn vốn chiết khấu)']:.2f} năm" if m['DPP (Thời gian hoàn vốn chiết khấu)'] != float('inf') else "Không hoàn vốn"
    col_metrics[3].metric("DPP (Thời gian hoàn vốn chiết khấu)", dpp_display)

    # 5. PHÂN TÍCH BẰNG AI
    st.markdown("---")
    st.header("5. Yêu cầu AI Phân tích Chuyên sâu")
    
    if st.button("Đề nghị Gemini Phân tích Hiệu quả Dự án"):
        with st.spinner('Đang gửi dữ liệu và chờ Gemini phân tích, thẩm định...'):
            ai_result = get_ai_analysis(st.session_state['metrics'], st.session_state['params'], API_KEY)
            st.markdown("**Kết quả Phân tích từ Gemini AI:**")
            st.info(ai_result)

