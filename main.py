import os
import tempfile
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from google.cloud import storage
from autonomous_ml_agent import AutonomousMLAgent
from dotenv import load_dotenv
import google.auth

# .env ファイルから環境変数を読み込みます
load_dotenv()

app = Flask(__name__)

# 環境変数にない場合、Google Cloud の認証情報から自動的にプロジェクトIDを取得します
default_project_id = None
credentials = None
try:
    credentials, default_project_id = google.auth.default()
except Exception:
    # 認証情報が見つからない場合はNoneのままにし、下のチェックでエラーを表示させます
    pass

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT") or default_project_id

if not PROJECT_ID:
    print("Error: Could not determine Google Cloud Project ID.")
    print("Please run: gcloud config set project [YOUR_PROJECT_ID]")
    exit(1)

if credentials:
    print(f"Authenticated as: {getattr(credentials, 'service_account_email', 'User Account')}")
print(f"Target Project ID: {PROJECT_ID}")

# GCSバケット名を環境変数から取得
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
if not GCS_BUCKET_NAME:
    print("Warning: GCS_BUCKET_NAME environment variable is not set. Model persistence will not work.")

# 安定性とクレジット利用を考慮し、Gemini 2.5 Flash を us-central1 で使用します
agent = AutonomousMLAgent(project_id=PROJECT_ID, location="us-central1", gcs_bucket_name=GCS_BUCKET_NAME)

# 学習済みモデルをキャッシュする変数
loaded_model = None

@app.route('/train', methods=['POST'])
def train():
    global loaded_model
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    target_column = request.form.get('target_column')
    
    if not target_column:
        return jsonify({"error": "target_column is required"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        success, message = agent.analyze_and_run(tmp_path, target_column)
        status_code = 200 if success else 500
        if not success:
            print(f"Agent Execution Error: {message}")
        else:
            # 学習成功時にキャッシュをクリア（次回予測時に再ロード）
            loaded_model = None
        return jsonify({"status": "success" if success else "error", "message": message}), status_code
    except Exception as e:
        print(f"Unhandled Exception: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.route('/predict', methods=['POST'])
def predict():
    global loaded_model
    
    # モデルがローカルに存在しない場合、GCSからダウンロードを試みる
    if not os.path.exists('model.joblib') and GCS_BUCKET_NAME:
        try:
            storage_client = storage.Client(project=PROJECT_ID)
            bucket = storage_client.bucket(GCS_BUCKET_NAME)
            blob = bucket.blob('model.joblib')
            blob.download_to_filename('model.joblib')
            print(f"Model downloaded from gs://{GCS_BUCKET_NAME}/model.joblib")
        except Exception as e:
            print(f"Failed to download model from GCS: {e}")
    if not os.path.exists('model.joblib'):
        return jsonify({"error": "Model not found. Please train first."}), 400

    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        # キャッシュがなければロード
        if loaded_model is None:
            loaded_model = joblib.load('model.joblib')

        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
        prediction = loaded_model.predict(df)
        return jsonify({"prediction": prediction.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
