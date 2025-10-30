
import torch
import torch.nn as nn
import torch.optim as optim

# Створення даних
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

# Визначення простої моделі
class LinearModel(nn.Module):
    def __init__(self):
        super(LinearModel, self).__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

# Ініціалізація моделі, функції втрат та оптимізатора
model =LinearModel()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Тренування моделі
for epoch in range(1000):
    model.train()

    # Прямий прохід
    outputs = model(X)
    loss = criterion(outputs, y)

    # Зворотній прохід та оптимізація
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 100 == 0:
        print(f'Epoch [{epoch+1}/1000], Loss: {loss.item():.4f}')

# Перевірка результату
model.eval()
with torch.no_grad():
    predicted = model(X).numpy()
    print(predicted)
    

X_test = torch.tensor([[5.0], [6.0], [7.0]])
with torch.no_grad():
    predicted = model(X_test).numpy()
    print(predicted)