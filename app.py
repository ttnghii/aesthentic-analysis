import streamlit as st
import pandas as pd
from utils import load_image_from_streamlit, convert_to_rgb, resize_with_aspect_ratio
from vision_engine import AestheticAnalyzer, compare_metrics, get_aesthetic_prescription

# Set page config
st.set_page_config(page_title="Aesthetic Analysis", layout="wide")

st.title("✨ Aesthetic Analysis & Recommendation MVP")

st.sidebar.markdown("""
### 📸 Hướng dẫn chụp ảnh chuẩn
1. **Ánh sáng**: Đảm bảo ánh sáng tự nhiên đầy đủ, chiếu thẳng vào mặt. Tránh đổ bóng cục bộ.
2. **Góc chụp**: Chụp thẳng chính diện, thả lỏng cơ mặt, mở mắt tự nhiên.
3. **Ảnh mộc**: Không sử dụng bất kỳ filter làm đẹp hay lớp trang điểm dày nào.
4. **Cùng tỷ lệ**: Cố gắng giữ khoảng cách từ camera đến khuôn mặt tương đương giữa các lần chụp để có kết quả chính xác nhất.
""")

st.write("Hãy tải lên ảnh tự chụp chân dung qua các khoảng thời gian khác nhau để AI phân tích tốc độ lão hóa và đưa ra lời khuyên chăm sóc phù hợp.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Ảnh Quá Khứ")
    past_file = st.file_uploader("Tải lên ảnh quá khứ", type=["jpg", "jpeg", "png"])

with col2:
    st.subheader("Ảnh Hiện Tại")
    current_file = st.file_uploader("Tải lên ảnh hiện tại", type=["jpg", "jpeg", "png"])

if past_file is not None and current_file is not None:
    if st.button("Bắt đầu Phân Tích", type="primary", use_container_width=True):
        with st.spinner("Đang kích hoạt AI xử lý và nhận diện khuôn mặt..."):
            past_img_bgr = load_image_from_streamlit(past_file)
            current_img_bgr = load_image_from_streamlit(current_file)
            
            if past_img_bgr is not None and current_img_bgr is not None:
                analyzer = AestheticAnalyzer()
                
                # Resize images to speed up processing and standardize MVP
                past_img_bgr = resize_with_aspect_ratio(past_img_bgr, width=800)
                current_img_bgr = resize_with_aspect_ratio(current_img_bgr, width=800)
                
                # Analyze past
                past_ann, past_metrics = analyzer.analyze_face(past_img_bgr)
                # Analyze current
                curr_ann, curr_metrics = analyzer.analyze_face(current_img_bgr)
                
                if past_ann is None or curr_ann is None or "error" in past_metrics or "error" in curr_metrics:
                    st.error("Hệ thống không thể phát hiện rõ khuôn mặt trong ảnh. Xin vui lòng thử ảnh chụp chính diện khác.")
                else:
                    st.success("Đã xử lý xong!")
                    
                    st.markdown("---")
                    st.markdown("###So sánh Khuôn Mặt qua xử lý AI")
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        st.image(convert_to_rgb(past_ann), caption="Quá khứ (Đã khoanh vùng phân tích)", use_container_width=True)
                    with res_col2:
                        st.image(convert_to_rgb(curr_ann), caption="Hiện tại (Đã khoanh vùng phân tích)", use_container_width=True)
                        
                    st.markdown("---")
                    st.markdown("###Bảng Chỉ Số (Scorecard)")
                    changes_dict = compare_metrics(past_metrics, curr_metrics)
                    
                    # Create dataframe for scorecard
                    df_data = []
                    for feature, data in changes_dict.items():
                        
                        df_data.append({
                            "Chỉ số phần tích": "Mật độ nếp nhăn (Forehead & Crows feet)" if feature == "wrinkle_density" else "Độ sần/Kết cấu da (Cheek)",
                            "Chỉ số (Quá khứ)": f"{data['past']:.5f}",
                            "Chỉ số (Hiện tại)": f"{data['current']:.5f}",
                            "Tỷ lệ biến đổi (%)": f"{data['change_percent']:+.2f}%"
                        })
                    st.dataframe(pd.DataFrame(df_data), use_container_width=True)
                    
                    st.markdown("---")
                    st.markdown("###Aesthetic Prescription (Phác đồ chăm sóc)")
                    prescriptions = get_aesthetic_prescription(changes_dict)
                    
                    for p in prescriptions:
                        severity_color = "🔴" if p["severity"] == "High" else ("🟠" if p["severity"] == "Medium" else "🟢")
                        st.markdown(f"#### {severity_color} {p['issue']}")
                        st.info(f"**Lời khuyên từ chuyên gia AI:**\n\n{p['recommendation']}")
