"""Các ví dụ còn lại trong slide: hệ chuyên gia, một nơ-ron,
MLP trên Iris, kiểm tra chéo và đánh giá mô hình."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("=== He chuyen gia: suy luan tien ===")
facts = {"sot", "ho", "dau_hong", "met_moi"}
rules = [
    ({"sot", "ho", "dau_hong"}, "nghi_cum"),
    ({"nghi_cum", "met_moi"}, "nen_nghi_ngoi"),
    ({"sot", "phat_ban"}, "nghi_soi"),
]
changed = True
while changed:
    changed = False
    for cond, concl in rules:
        if cond <= facts and concl not in facts:
            facts.add(concl)
            changed = True
            print("Ap dung luat ->", concl)
print("Su kien cuoi:", sorted(facts))

print("\n=== Mot no-ron ===")
x = np.array([2.0, 1.0, 3.0])
w = np.array([0.5, -1.0, 0.2])
b = 0.3
z = np.dot(w, x) + b
print("z =", round(z, 2),
      "| ReLU =", round(max(0.0, z), 2),
      "| sigmoid =", round(1 / (1 + np.exp(-z)), 3))

print("\n=== MLP tren Iris + kiem tra cheo + danh gia ===")
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)  # chỉ học tham số chuẩn hóa trên tập train
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(sc.transform(X_tr), y_tr)
print("MLP accuracy:", round(mlp.score(sc.transform(X_te), y_te), 3))

models = {
    "Cay quyet dinh": DecisionTreeClassifier(max_depth=3, random_state=0),
    "k-NN": KNeighborsClassifier(5),
    "MLP": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
}
for name, model in models.items():
    scores = cross_val_score(model, sc.transform(X), y, cv=5)
    print(f"{name:15s} CV5 = {scores.mean():.3f} +- {scores.std():.3f}")

pred = mlp.predict(sc.transform(X_te))
print("Accuracy:", round(accuracy_score(y_te, pred), 3))
print("Confusion matrix:\n", confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, target_names=load_iris().target_names))
