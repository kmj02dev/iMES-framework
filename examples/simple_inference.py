# 1. 클라이언트 생성
client = Client(model_name="simple-classifier")

# 2. 학습
train_inputs = [[0.1, 0.2], [0.3, 0.4], [0.8, 0.9], [0.7, 0.6]]
train_labels = [0, 0, 1, 1]

metrics = client.train(train_inputs, train_labels, epochs=20, lr=0.05)
print(f"loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.2%}")

# 3. 추론
preds = client.predict([[0.2, 0.3], [0.9, 0.8]])
print(preds)  # 예: [0, 1]
