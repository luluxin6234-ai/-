
# baccarat_streamlit_app.py
"""
Streamlit web app: 百家樂預測（教育 / 研究用途）
功能：
- 上傳 CSV（欄位: result，值 B/P/T）或使用模擬資料
- 建立特徵（過去 N 局 one-hot、次數、連勝長度）
- 訓練 RandomForest 或 LogisticRegression
- 顯示準確率、混淆矩陣、分類報告
- 對最後 past_n 局預測下一局機率

執行：
  pip install -r requirements.txt
  streamlit run baccarat_streamlit_app.py

注意：此應用僅供學習/研究，不能保證獲利。
"""

import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

st.set_page_config(page_title="百家樂預測 (研究用)", layout="wide")
st.title("🎲 百家樂預測 — Streamlit 版（研究／教學用途）")

# ---------------------- UI: 左側控制 ----------------------
with st.sidebar:
    st.header("設定")
    past_n = st.number_input("過去 N 局作為特徵 (past_n)", min_value=1, max_value=32, value=8, step=1)
    model_choice = st.selectbox("模型", options=["RandomForest", "LogisticRegression"], index=0)
    test_size = st.slider("測試集比例", min_value=0.05, max_value=0.5, value=0.2, step=0.05)
    random_state = st.number_input("random_state", min_value=0, max_value=9999, value=42)
    st.markdown("---")
    st.markdown("**上傳資料 (CSV)**")
    uploaded_file = st.file_uploader("上傳你的歷史牌路 CSV（欄位：result，值 B/P/T）", type=['csv'])
    use_sim = st.checkbox("使用模擬資料（若未上傳）", value=True)
    st.markdown("---")
    if st.button("開始訓練"):
        st.session_state['run_train'] = True

# ---------------------- 載入或模擬資料 ----------------------
@st.cache_data
def simulate_history(n_rounds=2000, seed=1):
    rng = np.random.RandomState(seed)
    probs = [0.45, 0.45, 0.10]
    choices = rng.choice(['B','P','T'], size=n_rounds, p=probs)
    return pd.DataFrame({'result': choices})

def load_history_from_file(uploaded):
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"讀取 CSV 失敗: {e}")
        return None
    cols = [c for c in df.columns if c.lower()=='result' or c.lower()=='結果']
    if not cols:
        st.error("CSV 中找不到 'result' 欄位（或 '結果'）。請把牌路一欄命名為 result，值為 B/P/T。")
        return None
    df = df[[cols[0]]].rename(columns={cols[0]:'result'})
    df['result'] = df['result'].astype(str).str.strip().str.upper()
    df = df[df['result'].isin(['B','P','T'])].reset_index(drop=True)
    return df

if uploaded_file is not None:
    df = load_history_from_file(uploaded_file)
    if df is None:
        st.stop()
else:
    if use_sim:
        df = simulate_history(n_rounds=2000, seed=random_state)
    else:
        st.info("請上傳 CSV 或勾選模擬資料再點選「開始訓練」。")
        df = None

if df is None:
    st.stop()

st.subheader("資料預覽")
st.write(f"共 {len(df)} 局，頭 20 筆：")
st.dataframe(df.head(20))

# ---------------------- 特徵工程 ----------------------
def build_features(df, past_n=8):
    results = df['result'].tolist()
    X_rows, y = [], []
    for i in range(past_n, len(results)):
        window = results[i-past_n:i]
        onehot = []
        for r in window:
            if r == 'B': onehot.extend([1,0,0])
            elif r == 'P': onehot.extend([0,1,0])
            else: onehot.extend([0,0,1])
        count_B = window.count('B')
        count_P = window.count('P')
        count_T = window.count('T')
        streak_type = window[-1]
        streak_len = 1
        for j in range(len(window)-2, -1, -1):
            if window[j] == streak_type:
                streak_len += 1
            else:
                break
        last = window[-1]
        last_enc = [1 if last=='B' else 0, 1 if last=='P' else 0, 1 if last=='T' else 0]
        features = onehot + [count_B, count_P, count_T, streak_len] + last_enc
        X_rows.append(features)
        y.append(results[i])
    col_names = []
    for k in range(past_n):
        col_names += [f'pos{-(past_n-k)}_B', f'pos{-(past_n-k)}_P', f'pos{-(past_n-k)}_T']
    col_names += ['count_B','count_P','count_T','streak_len','last_B','last_P','last_T']
    X = pd.DataFrame(X_rows, columns=col_names)
    y = pd.Series(y, name='target')
    return X, y

# ---------------------- 訓練 ----------------------
if 'run_train' not in st.session_state:
    st.session_state['run_train'] = False

if st.session_state['run_train']:
    with st.spinner('訓練中...'):
        X, y = build_features(df, past_n=past_n)
        if len(X) < 10:
            st.error("資料太少，無法訓練。請提供更多局數或降低 past_n。")
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, shuffle=True)
            if model_choice == 'RandomForest':
                model = RandomForestClassifier(n_estimators=200, random_state=random_state)
            else:
                model = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', random_state=random_state)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            cm = confusion_matrix(y_test, preds, labels=['B','P','T'])
            report = classification_report(y_test, preds, labels=['B','P','T'])

            st.success('訓練完成')
            st.metric("測試準確率 (accuracy)", f"{acc:.4f}")

            col1, col2 = st.columns([2,1])
            with col1:
                st.subheader('混淆矩陣 (rows=true, cols=pred B/P/T)')
                fig, ax = plt.subplots()
                im = ax.imshow(cm, interpolation='nearest')
                ax.set_xticks(np.arange(3)); ax.set_yticks(np.arange(3))
                ax.set_xticklabels(['B','P','T']); ax.set_yticklabels(['B','P','T'])
                ax.set_xlabel('Predicted'); ax.set_ylabel('True')
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, cm[i, j], ha="center", va="center")
                st.pyplot(fig)

            with col2:
                st.subheader('分類報告')
                st.text(report)

            st.subheader('針對最後一組過去資料預測下一局機率')
            def predict_next_local(model, df, past_n=8):
                last_window = df['result'].tolist()[-past_n:]
                onehot = []
                for r in last_window:
                    if r == 'B': onehot.extend([1,0,0])
                    elif r == 'P': onehot.extend([0,1,0])
                    else: onehot.extend([0,0,1])
                count_B = last_window.count('B')
                count_P = last_window.count('P')
                count_T = last_window.count('T')
                streak_type = last_window[-1]
                streak_len = 1
                for j in range(len(last_window)-2, -1, -1):
                    if last_window[j] == streak_type:
                        streak_len += 1
                    else:
                        break
                last = last_window[-1]
                last_enc = [1 if last=='B' else 0, 1 if last=='P' else 0, 1 if last=='T' else 0]
                feat = np.array([onehot + [count_B, count_P, count_T, streak_len] + last_enc])
                probs = model.predict_proba(feat)[0]
                classes = model.classes_
                prob_dict = {cls: float(probs[i]) for i,cls in enumerate(classes)}
                for c in ['B','P','T']:
                    if c not in prob_dict:
                        prob_dict[c] = 0.0
                return prob_dict

            probs = predict_next_local(model, df, past_n=past_n)
            st.table(pd.DataFrame([probs]).T.rename(columns={0:'probability'}))

            st.markdown('---')
            st.caption('提醒：百家樂高度隨機且賭場有優勢。此工具僅供研究與學習。')

            # allow download of model predictions on test set
            st.subheader('將測試結果匯出為 CSV')
            export_df = X_test.copy()
            export_df['true'] = y_test.values
            export_df['pred'] = model.predict(X_test)
            csv_buf = export_df.to_csv(index=False)
            st.download_button('下載測試集預測結果 (CSV)', csv_buf, file_name='baccarat_test_predictions.csv', mime='text/csv')

else:
    st.info('在側邊欄選好設定並按「開始訓練」來啟動模型。')

# Footer
st.markdown('\n---\n')
st.write('Developed for educational purposes. 如需把此應用部署到網路或加入更複雜的模型（LSTM、回測策略），我可以協助。')
