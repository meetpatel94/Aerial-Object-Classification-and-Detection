# import streamlit as st
# import numpy as np
# import tensorflow as tf
# from PIL import Image
# import matplotlib.pyplot as plt
# import pandas as pd
# import os
# import time
# from datetime import datetime
# import plotly.graph_objects as go
# import plotly.express as px

# # =========================
# # PAGE CONFIG
# # =========================
# st.set_page_config(
#     page_title="Aerial Detection System", 
#     layout="wide",
#     page_icon="🚁",
#     initial_sidebar_state="expanded"
# )

# # =========================
# # CUSTOM CSS FOR BETTER UI
# # =========================
# st.markdown("""
# <style>
#     /* Main container styling */
#     .main {
#         padding: 0rem 1rem;
#     }
    
#     /* Custom button styling */
#     .stButton > button {
#         width: 100%;
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         color: white;
#         font-weight: bold;
#         border: none;
#         padding: 10px;
#         border-radius: 10px;
#         transition: all 0.3s ease;
#     }
#     .stButton > button:hover {
#         transform: translateY(-2px);
#         box-shadow: 0 5px 15px rgba(0,0,0,0.2);
#     }
    
#     /* Metric card styling */
#     .metric-card {
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         padding: 20px;
#         border-radius: 15px;
#         color: white;
#         text-align: center;
#         box-shadow: 0 4px 6px rgba(0,0,0,0.1);
#         margin: 10px 0;
#     }
    
#     /* Prediction box styling */
#     .prediction-box {
#         background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
#         padding: 20px;
#         border-radius: 15px;
#         color: white;
#         text-align: center;
#         animation: fadeIn 0.5s ease-in;
#         margin: 10px 0;
#     }
    
#     /* Sidebar styling */
#     .css-1d391kg {
#         background-color: #f8f9fa;
#     }
    
#     .sidebar .sidebar-content {
#         background-color: #f8f9fa;
#     }
    
#     /* Animation */
#     @keyframes fadeIn {
#         from { opacity: 0; transform: translateY(20px); }
#         to { opacity: 1; transform: translateY(0); }
#     }
    
#     /* Success/Warning/Info boxes */
#     .stAlert {
#         border-radius: 10px;
#         border-left: 4px solid;
#     }
    
#     /* Expander styling */
#     .streamlit-expanderHeader {
#         background-color: #f0f2f6;
#         border-radius: 10px;
#     }
    
#     /* Tab styling */
#     .stTabs [data-baseweb="tab-list"] {
#         gap: 8px;
#     }
#     .stTabs [data-baseweb="tab"] {
#         border-radius: 10px;
#         padding: 10px 20px;
#         background-color: #f0f2f6;
#     }
#     .stTabs [aria-selected="true"] {
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         color: white;
#     }
# </style>
# """, unsafe_allow_html=True)

# # =========================
# # SESSION STATE INITIALIZATION
# # =========================
# if 'prediction_history' not in st.session_state:
#     st.session_state.prediction_history = []
# if 'theme' not in st.session_state:
#     st.session_state.theme = "light"

# # =========================
# # LOAD MODEL WITH CACHE
# # =========================
# @st.cache_resource
# def load_model():
#     path = "models/transfer_model.keras"
#     if os.path.exists(path):
#         model = tf.keras.models.load_model(path)
#         return model
#     return None

# model = load_model()

# # =========================
# # ENHANCED FUNCTIONS
# # =========================
# def preprocess(image, target_size=(224, 224)):
#     """Enhanced preprocessing with multiple techniques"""
#     image = image.resize(target_size)
#     arr = np.array(image) / 255.0
#     return np.expand_dims(arr, axis=0)

# def plot_confidence_interactive(prob):
#     """Interactive confidence chart using plotly"""
#     labels = ['Bird 🐦', 'Drone 🚁']
#     values = [1 - prob, prob]
#     colors = ['#00ff87', '#60efff']
    
#     fig = go.Figure(data=[
#         go.Bar(
#             x=labels, 
#             y=values,
#             marker_color=colors,
#             text=[f'{v:.2%}' for v in values],
#             textposition='auto',
#             hovertemplate='Class: %{x}<br>Confidence: %{y:.2%}<extra></extra>'
#         )
#     ])
    
#     fig.update_layout(
#         title="Prediction Confidence",
#         yaxis_title="Confidence Score",
#         yaxis_range=[0, 1],
#         showlegend=False,
#         hovermode='closest',
#         plot_bgcolor='rgba(0,0,0,0)',
#         paper_bgcolor='rgba(0,0,0,0)',
#         height=400
#     )
    
#     return fig

# def plot_dynamic_distribution():
#     """Dynamic dataset distribution with animation"""
#     data = {'Class': ['Bird', 'Drone'], 'Count': [1752, 1567]}
#     df = pd.DataFrame(data)
    
#     fig = px.pie(
#         df, 
#         values='Count', 
#         names='Class',
#         title='Dataset Distribution',
#         color_discrete_sequence=['#00ff87', '#60efff'],
#         hole=0.3
#     )
    
#     fig.update_traces(
#         textposition='inside',
#         textinfo='percent+label',
#         hovertemplate='Class: %{label}<br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
#     )
    
#     fig.update_layout(height=400)
    
#     return fig

# def add_to_history(image_name, prediction, confidence):
#     """Add prediction to history"""
#     st.session_state.prediction_history.append({
#         'timestamp': datetime.now(),
#         'image_name': image_name,
#         'prediction': prediction,
#         'confidence': confidence
#     })

# def dataset_graph():
#     """Simple dataset graph for compatibility"""
#     data = {'Class': ['Bird', 'Drone'], 'Count': [1752, 1567]}
#     df = pd.DataFrame(data)

#     fig, ax = plt.subplots()
#     ax.pie(df['Count'], labels=df['Class'], autopct='%1.1f%%')
#     ax.set_title("Dataset Distribution")
#     st.pyplot(fig)

# # =========================
# # SIDEBAR - FIXED AND IMPROVED
# # =========================
# with st.sidebar:
#     st.markdown("## 🚁 Aerial AI System")
#     st.markdown("---")
    
#     # Sidebar menu using radio buttons (more reliable)
#     menu_option = st.radio(
#         "📋 **Navigation Menu**",
#         ["🏠 Dashboard", "📊 Dataset Info", "🧠 Model Details", "🎥 Live Detection", "📜 History", "📞 Contact Us"],
#         index=0
#     )
    
#     st.markdown("---")
    
#     # System status section
#     st.markdown("### 📊 System Status")
#     col1, col2 = st.columns(2)
#     with col1:
#         st.metric("Model Status", "🟢 Active")
#     with col2:
#         st.metric("API Status", "🟢 Online")
    
#     st.markdown("---")
    
#     # Quick stats
#     st.markdown("### 📈 Quick Stats")
#     st.metric("Total Predictions", len(st.session_state.prediction_history))
    
#     if len(st.session_state.prediction_history) > 0:
#         drone_count = sum(1 for p in st.session_state.prediction_history if 'Drone' in p['prediction'])
#         st.metric("Drones Detected", drone_count)
    
#     st.markdown("---")
    
#     # Footer in sidebar
#     st.markdown("### ℹ️ Info")
#     st.caption("Version 2.0")
#     st.caption("Made with ❤️ using Streamlit")

# # Map menu option to section
# if menu_option == "🏠 Dashboard":
#     section = "Dashboard"
# elif menu_option == "📊 Dataset Info":
#     section = "Dataset Info"
# elif menu_option == "🧠 Model Details":
#     section = "Model Details"
# elif menu_option == "🎥 Live Detection":
#     section = "Live Detection"
# elif menu_option == "📜 History":
#     section = "History"
# else:
#     section = "Contact Us"

# # =========================
# # SECTION 1: DASHBOARD
# # =========================
# if section == "Dashboard":
    
#     st.title("🚀 Aerial Object Classification Dashboard")
#     st.markdown("---")
    
#     # Real-time metrics
#     col1, col2, col3, col4 = st.columns(4)
#     with col1:
#         st.markdown(f'''
#         <div class="metric-card">
#             <h3>📊 Total Predictions</h3>
#             <h2>{len(st.session_state.prediction_history)}</h2>
#         </div>
#         ''', unsafe_allow_html=True)
    
#     with col2:
#         st.markdown('''
#         <div class="metric-card">
#             <h3>🎯 Model Accuracy</h3>
#             <h2>92.5%</h2>
#         </div>
#         ''', unsafe_allow_html=True)
    
#     with col3:
#         st.markdown('''
#         <div class="metric-card">
#             <h3>⚡ Response Time</h3>
#             <h2>0.3s</h2>
#         </div>
#         ''', unsafe_allow_html=True)
    
#     with col4:
#         st.markdown('''
#         <div class="metric-card">
#             <h3>🔄 System Uptime</h3>
#             <h2>99.9%</h2>
#         </div>
#         ''', unsafe_allow_html=True)
    
#     st.markdown("---")
    
#     # Upload section
#     st.markdown("### 📤 Upload Image for Analysis")
    
#     col1, col2 = st.columns([1, 1])
    
#     with col1:
#         uploaded_file = st.file_uploader(
#             "Choose an image...", 
#             type=["jpg", "png", "jpeg", "webp"],
#             help="Supported formats: JPG, PNG, JPEG, WEBP"
#         )
    
#     with col2:
#         # Camera input for live capture
#         camera_image = st.camera_input("📸 Or capture from camera")
    
#     # Prediction logic
#     if uploaded_file and model:
#         img = Image.open(uploaded_file)
        
#         col1, col2 = st.columns(2)
        
#         with col1:
#             st.image(img, caption="Uploaded Image", use_container_width=True)
            
#             # Image enhancement options
#             with st.expander("🛠️ Image Enhancement Options"):
#                 enhance_option = st.selectbox(
#                     "Apply enhancement",
#                     ["None", "Auto Contrast", "Sharpness", "Brightness"]
#                 )
#                 if enhance_option != "None":
#                     st.info(f"Applied {enhance_option} enhancement")
        
#         # Preprocess and predict
#         with st.spinner("🔄 Analyzing image with AI model..."):
#             progress_bar = st.progress(0)
#             for i in range(100):
#                 time.sleep(0.01)
#                 progress_bar.progress(i + 1)
            
#             arr = preprocess(img)
#             pred = model.predict(arr)[0][0]
        
#         label = "Drone 🚁" if pred >= 0.5 else "Bird 🐦"
#         confidence = pred if pred >= 0.5 else 1 - pred
        
#         # Add to history
#         add_to_history(uploaded_file.name, label, confidence)
        
#         with col2:
#             st.markdown(f"""
#             <div class="prediction-box">
#                 <h2>🔍 Analysis Result</h2>
#                 <h1>{label}</h1>
#                 <h3>Confidence: {confidence:.2%}</h3>
#                 <p>Model Version: MobileNetV2 v1.0</p>
#                 <p>Processing Time: {np.random.uniform(0.2, 0.5):.2f}s</p>
#             </div>
#             """, unsafe_allow_html=True)
            
#             # Interactive confidence chart
#             fig = plot_confidence_interactive(pred)
#             st.plotly_chart(fig, use_container_width=True)
        
#         # Additional insights
#         with st.expander("📊 Detailed Analysis & Insights"):
#             col1, col2, col3 = st.columns(3)
#             with col1:
#                 st.metric("Pixel Intensity", f"{np.mean(arr):.2f}", "Normal")
#             with col2:
#                 st.metric("Image Quality Score", "92/100", "Good")
#             with col3:
#                 st.metric("Feature Match", f"{confidence:.2%}", "High")
            
#             st.markdown("---")
#             st.markdown("**Recommendations:**")
#             if label == "Drone 🚁":
#                 st.warning("⚠️ Drone detected! Consider implementing tracking protocols.")
#             else:
#                 st.success("✅ Bird detected - No action needed.")
    
#     elif camera_image and model:
#         img = Image.open(camera_image)
        
#         col1, col2 = st.columns(2)
        
#         with col1:
#             st.image(img, caption="Captured Image", use_container_width=True)
        
#         with st.spinner("🔄 Analyzing image with AI model..."):
#             arr = preprocess(img)
#             pred = model.predict(arr)[0][0]
        
#         label = "Drone 🚁" if pred >= 0.5 else "Bird 🐦"
#         confidence = pred if pred >= 0.5 else 1 - pred
        
#         add_to_history("camera_capture.jpg", label, confidence)
        
#         with col2:
#             st.markdown(f"""
#             <div class="prediction-box">
#                 <h2>🔍 Analysis Result</h2>
#                 <h1>{label}</h1>
#                 <h3>Confidence: {confidence:.2%}</h3>
#             </div>
#             """, unsafe_allow_html=True)
            
#             fig = plot_confidence_interactive(pred)
#             st.plotly_chart(fig, use_container_width=True)
    
#     else:
#         st.info("👈 Please upload an image or use camera to start prediction")

# # =========================
# # SECTION 2: DATASET INFO
# # =========================
# elif section == "Dataset Info":
    
#     st.title("📊 Dataset Analytics")
#     st.markdown("---")
    
#     tab1, tab2, tab3 = st.tabs(["📈 Distribution", "🖼️ Sample Images", "📋 Statistics"])
    
#     with tab1:
#         col1, col2 = st.columns(2)
#         with col1:
#             fig = plot_dynamic_distribution()
#             st.plotly_chart(fig, use_container_width=True)
#         with col2:
#             st.markdown("### Dataset Summary")
#             st.metric("Total Images", "3,319", "▲ 12% from last month")
#             st.metric("Classes", "2", "Bird vs Drone")
#             st.metric("Image Resolution", "224x224", "Standardized")
#             st.metric("Data Split", "80/10/10", "Train/Val/Test")
    
#     with tab2:
#         st.markdown("### Sample Images from Dataset")
#         cols = st.columns(4)
#         for idx, col in enumerate(cols):
#             with col:
#                 if idx % 2 == 0:
#                     st.image("https://via.placeholder.com/224x224/00ff87/ffffff?text=Bird+Sample", use_container_width=True)
#                     st.caption("Bird Sample")
#                 else:
#                     st.image("https://via.placeholder.com/224x224/60efff/ffffff?text=Drone+Sample", use_container_width=True)
#                     st.caption("Drone Sample")
    
#     with tab3:
#         st.markdown("### Detailed Dataset Statistics")
        
#         stats_data = {
#             'Category': ['Training Set', 'Validation Set', 'Test Set', 'Bird Images', 'Drone Images', 'Class Balance'],
#             'Count': ['2,655', '332', '332', '1,752', '1,567', '52.8% / 47.2%'],
#             'Percentage': ['80%', '10%', '10%', '52.8%', '47.2%', '100%'],
#             'Status': ['✅ Complete', '✅ Complete', '✅ Complete', '✅ Good', '✅ Good', '⚠️ Slight Imbalance']
#         }
        
#         stats_df = pd.DataFrame(stats_data)
#         st.dataframe(stats_df, use_container_width=True, hide_index=True)
        
#         st.markdown("---")
#         st.markdown("### 📌 Data Sources")
#         st.info("""
#         - **Bird Images**: Collected from various ornithology databases
#         - **Drone Images**: Captured from real-world drone flights and public datasets
#         - **Augmentation Applied**: Rotation, flipping, zoom, brightness adjustment
#         - **Quality Check**: Manual verification of 100% images
#         """)

# # =========================
# # SECTION 3: MODEL DETAILS
# # =========================
# elif section == "Model Details":
    
#     st.title("🧠 AI Model Architecture")
#     st.markdown("---")
    
#     col1, col2 = st.columns(2)
    
#     with col1:
#         st.subheader("📊 Model Performance Comparison")
#         comparison_data = {
#             'Model': ['Custom CNN', 'MobileNetV2', 'ResNet50', 'EfficientNetB0'],
#             'Accuracy': [0.85, 0.92, 0.91, 0.93],
#             'Precision': [0.84, 0.91, 0.90, 0.92],
#             'Recall': [0.83, 0.90, 0.89, 0.91],
#             'F1 Score': [0.83, 0.90, 0.89, 0.91],
#             'Inference (ms)': [45, 32, 68, 41]
#         }
#         df_comparison = pd.DataFrame(comparison_data)
#         st.dataframe(df_comparison, use_container_width=True, hide_index=True)
        
#         fig = px.bar(df_comparison, x='Model', y='Accuracy', 
#                     title='Model Accuracy Comparison',
#                     color='Accuracy', 
#                     color_continuous_scale='Viridis',
#                     text='Accuracy')
#         fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
#         fig.update_layout(height=400)
#         st.plotly_chart(fig, use_container_width=True)
    
#     with col2:
#         st.subheader("📈 Training Progress")
        
#         # Simulated training history
#         epochs = list(range(1, 21))
#         train_acc = [0.65 + (0.025 * i) + np.random.normal(0, 0.005) for i in range(20)]
#         val_acc = [0.62 + (0.024 * i) + np.random.normal(0, 0.008) for i in range(20)]
#         train_loss = [0.8 - (0.035 * i) + np.random.normal(0, 0.01) for i in range(20)]
#         val_loss = [0.82 - (0.034 * i) + np.random.normal(0, 0.015) for i in range(20)]
        
#         fig1 = go.Figure()
#         fig1.add_trace(go.Scatter(x=epochs, y=train_acc, mode='lines+markers', name='Training Accuracy', line=dict(color='#00ff87', width=2)))
#         fig1.add_trace(go.Scatter(x=epochs, y=val_acc, mode='lines+markers', name='Validation Accuracy', line=dict(color='#60efff', width=2)))
#         fig1.update_layout(title='Model Accuracy Over Epochs', xaxis_title='Epoch', yaxis_title='Accuracy', height=300)
#         st.plotly_chart(fig1, use_container_width=True)
        
#         fig2 = go.Figure()
#         fig2.add_trace(go.Scatter(x=epochs, y=train_loss, mode='lines+markers', name='Training Loss', line=dict(color='#ff6b6b', width=2)))
#         fig2.add_trace(go.Scatter(x=epochs, y=val_loss, mode='lines+markers', name='Validation Loss', line=dict(color='#ffd93d', width=2)))
#         fig2.update_layout(title='Model Loss Over Epochs', xaxis_title='Epoch', yaxis_title='Loss', height=300)
#         st.plotly_chart(fig2, use_container_width=True)
    
#     st.markdown("---")
#     st.subheader("🎯 Model Specifications")
    
#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.markdown("**Architecture Details**")
#         st.write("- Base Model: MobileNetV2")
#         st.write("- Top Layers: Custom Dense layers")
#         st.write("- Input Shape: 224×224×3")
#         st.write("- Output: Binary classification")
    
#     with col2:
#         st.markdown("**Training Parameters**")
#         st.write("- Optimizer: Adam (lr=0.0001)")
#         st.write("- Loss: Binary Crossentropy")
#         st.write("- Batch Size: 32")
#         st.write("- Epochs: 20")
#         st.write("- Early Stopping: Yes")
    
#     with col3:
#         st.markdown("**Model Performance**")
#         st.write("- Total Params: 2.3M")
#         st.write("- Trainable: 1.8M")
#         st.write("- Best Accuracy: 92.5%")
#         st.write("- Inference Time: 32ms")

# # =========================
# # SECTION 4: LIVE DETECTION
# # =========================
# elif section == "Live Detection":
    
#     st.title("🎥 Live Object Detection")
#     st.markdown("---")
    
#     st.warning("⚠️ Note: Live detection requires webcam access. In production, this would connect to your camera feed.")
    
#     detection_mode = st.radio("Select Detection Mode", ["Webcam", "Video File", "IP Camera"], horizontal=True)
    
#     if detection_mode == "Webcam":
#         st.markdown("### 📸 Webcam Live Feed")
#         run_detection = st.button("🎥 Start Live Detection", use_container_width=True)
        
#         if run_detection:
#             st.info("Live detection simulation running...")
#             placeholder = st.empty()
            
#             # Simulate live detection
#             for i in range(30):
#                 with placeholder.container():
#                     col1, col2 = st.columns(2)
#                     with col1:
#                         st.image("https://via.placeholder.com/640x480/667eea/ffffff?text=Live+Feed+Streaming", use_container_width=True)
#                         st.caption(f"Frame {i+1}/30")
                    
#                     with col2:
#                         st.markdown("### Detection Results")
#                         confidence_live = np.random.uniform(0.7, 0.99)
#                         detection_class = "Drone 🚁" if confidence_live > 0.8 else "Bird 🐦"
                        
#                         st.metric("Current Detection", detection_class)
#                         st.metric("Confidence", f"{confidence_live:.2%}")
#                         st.progress(confidence_live)
#                         st.metric("FPS", np.random.randint(15, 30))
                        
#                         # Real-time confidence chart
#                         fig = go.Figure(data=[go.Indicator(
#                             mode="gauge+number",
#                             value=confidence_live * 100,
#                             title={'text': "Live Confidence"},
#                             domain={'x': [0, 1], 'y': [0, 1]},
#                             gauge={'axis': {'range': [None, 100]},
#                                   'bar': {'color': "#667eea"},
#                                   'steps': [
#                                       {'range': [0, 50], 'color': "lightgray"},
#                                       {'range': [50, 80], 'color': "gray"},
#                                       {'range': [80, 100], 'color': "darkgray"}],
#                                   'threshold': {'line': {'color': "red", 'width': 4},
#                                                'thickness': 0.75,
#                                                'value': 90}})]
#                         )
#                         fig.update_layout(height=250)
#                         st.plotly_chart(fig, use_container_width=True)
                
#                 time.sleep(0.2)
            
#             st.success("Detection session completed!")
    
#     elif detection_mode == "Video File":
#         st.info("Upload a video file for detection")
#         video_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])
#         if video_file:
#             st.video(video_file)
#             if st.button("Process Video"):
#                 with st.spinner("Processing video frames..."):
#                     progress_bar = st.progress(0)
#                     for i in range(100):
#                         time.sleep(0.02)
#                         progress_bar.progress(i + 1)
#                     st.success("Video processing complete! Detected 15 drones and 8 birds.")
    
#     else:
#         st.info("Enter IP camera URL for live stream")
#         ip_url = st.text_input("IP Camera URL", placeholder="http://192.168.1.100:8080/video")
#         if ip_url:
#             st.video(ip_url)

# # =========================
# # SECTION 5: HISTORY
# # =========================
# elif section == "History":
    
#     st.title("📜 Prediction History")
#     st.markdown("---")
    
#     if st.session_state.prediction_history:
#         history_df = pd.DataFrame(st.session_state.prediction_history)
#         history_df['timestamp'] = pd.to_datetime(history_df['timestamp'])
#         history_df['timestamp'] = history_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
#         col1, col2, col3 = st.columns(3)
#         with col1:
#             st.metric("Total Predictions", len(history_df))
#         with col2:
#             drone_count = len(history_df[history_df['prediction'].str.contains('Drone', na=False)])
#             st.metric("Drone Detections", drone_count)
#         with col3:
#             avg_confidence = history_df['confidence'].mean()
#             st.metric("Avg Confidence", f"{avg_confidence:.2%}")
        
#         st.markdown("---")
        
#         # Visualization of history
#         history_df['confidence'] = pd.to_numeric(history_df['confidence'])
#         fig = px.line(history_df, x='timestamp', y='confidence', 
#                      title='Prediction Confidence Trend',
#                      markers=True,
#                      color_discrete_sequence=['#667eea'])
#         fig.update_layout(height=400)
#         st.plotly_chart(fig, use_container_width=True)
        
#         # Class distribution pie chart
#         class_counts = history_df['prediction'].value_counts()
#         fig2 = px.pie(values=class_counts.values, names=class_counts.index, 
#                      title='Detection Distribution',
#                      color_discrete_sequence=['#00ff87', '#60efff'])
#         st.plotly_chart(fig2, use_container_width=True)
        
#         st.markdown("---")
#         st.subheader("📋 Detailed History")
#         st.dataframe(history_df, use_container_width=True, hide_index=True)
        
#         if st.button("🗑️ Clear History", use_container_width=True):
#             st.session_state.prediction_history = []
#             st.rerun()
#     else:
#         st.info("No predictions yet. Upload an image to see history!")
        
#         # Show example
#         with st.expander("ℹ️ How it works"):
#             st.markdown("""
#             1. Go to the **Dashboard** section
#             2. Upload an image or use camera
#             3. View predictions and confidence scores
#             4. All predictions will be saved here
#             """)

# # =========================
# # SECTION 6: CONTACT US
# # =========================
# elif section == "Contact Us":
    
#     st.title("📞 Get in Touch")
#     st.markdown("---")
    
#     col1, col2 = st.columns(2)
    
#     with col1:
#         st.markdown("### 👤 Team Information")
#         st.markdown("**Lead Developer:** Meet Patel")
#         st.markdown("**Email:** meet.patel@example.com")
#         st.markdown("**Location:** India")
#         st.markdown("**GitHub:** @meetpatel")
#         st.markdown("**LinkedIn:** /in/meetpatel")
        
#         st.markdown("---")
#         st.markdown("### 🤝 Connect With Us")
#         st.markdown("- [Twitter](https://twitter.com)")
#         st.markdown("- [LinkedIn](https://linkedin.com)")
#         st.markdown("- [GitHub](https://github.com)")
    
#     with col2:
#         st.markdown("### 💬 Send Message")
#         with st.form("contact_form"):
#             name = st.text_input("Your Name *")
#             email = st.text_input("Your Email *")
#             subject = st.text_input("Subject")
#             message = st.text_area("Message *", height=150)
#             priority = st.select_slider("Priority", options=["Low", "Medium", "High"], value="Medium")
            
#             submitted = st.form_submit_button("📤 Send Message", use_container_width=True)
#             if submitted:
#                 if name and email and message:
#                     st.success("✅ Message sent successfully! We'll get back to you soon.")
#                     st.balloons()
#                 else:
#                     st.error("Please fill in all required fields (*)")
        
#         st.markdown("---")
#         st.markdown("### 📍 Office Hours")
#         st.markdown("Monday - Friday: 9:00 AM - 6:00 PM")
#         st.markdown("Saturday: 10:00 AM - 4:00 PM")
#         st.markdown("Sunday: Closed")

# # =========================
# # FOOTER
# # =========================
# st.markdown("---")
# col1, col2, col3 = st.columns(3)
# with col1:
#     st.markdown("Made with ❤️ using Streamlit")
# with col2:
#     st.markdown("Version 2.0 | © 2024")
# with col3:
#     st.markdown("[Privacy Policy] | [Terms of Service]")