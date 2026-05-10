# Autonomous MLOps Multi-Agent System with Gemini 2.5 Flash

このプロジェクトは、Gemini 2.5 Flash (Vertex AI) を活用し、4つの専門エージェントが協調してデータ分析、戦略立案、コーディング、および自己改善を行う自律型MLOpsシステムです。

## セットアップ

### 1. 環境構築 (macOS)
```bash
# OpenMPのインストール (LightGBM実行に必要)
brew install libomp

# Python 仮想環境の作成とライブラリのインストール
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Google Cloud 認証
```bash
# Google Cloud SDKのインストール後
gcloud init
gcloud auth application-default login
gcloud auth application-default set-quota-project [YOUR_PROJECT_ID]
```

### 3. 環境変数の設定
`.env` ファイルを作成し、以下の内容を設定します。
```dotenv
GOOGLE_CLOUD_PROJECT=your-project-id
GCS_BUCKET_NAME=your-bucket-name
```

## 実行方法

### ローカル実行
```bash
python main.py
```

### テストリクエスト
別のターミナルからCSVを送信して学習を開始します。
`project_name` を指定することで、実験結果がフォルダごとに整理されます。
```bash
curl -X POST \
     -F "file=@test.csv" \
     -F "target_column=target" \
     -F "project_name=my_first_experiment" \
     http://127.0.0.1:8080/train
```

学習後、予測を行います。
```bash
curl -X POST -H "Content-Type: application/json" \
     -d '{"feature1": 35, "feature2": 45}' \
     http://127.0.0.1:8080/predict
```

## デプロイ (Cloud Run)

```bash
gcloud run deploy ml-agent-service \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GOOGLE_CLOUD_PROJECT=[YOUR_PROJECT_ID],GCS_BUCKET_NAME=[YOUR_BUCKET_NAME]
```

## アーキテクチャ
- **Gemini 2.5 Flash**: データ分析、特徴量生成、学習コードの生成およびエラー時の自己修復。
- **Vertex AI**: Google Cloud 上でのスケーラブルなモデル推論。
- **Cloud Run**: サーバーレスなAPI実行環境。
- **Cloud Storage**: 学習済みモデル (`model.joblib`) の永続化。