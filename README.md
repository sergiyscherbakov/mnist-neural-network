# 🧠 MNIST Handwritten Digit Classification using Neural Network

## Автор
**Розробник:** Сергій Щербаков
**Email:** sergiyscherbakov@ukr.net
**Telegram:** @s_help_2010

### 💰 Підтримати розробку
Задонатити на каву USDT (BINANCE SMART CHAIN):
**`0xDFD0A23d2FEd7c1ab8A0F9A4a1F8386832B6f95A`**

---

## 📋 Опис проекту

Цей проект демонструє класифікацію рукописних цифр з датасету MNIST за допомогою повнозв'язної нейронної мережі (Feedforward Neural Network) на PyTorch. Модель навчена розпізнавати цифри від 0 до 9 з точністю **96.23%**.

### Основні характеристики:
- Датасет: MNIST (70,000 зображень 28x28 пікселів)
- Фреймворк: PyTorch
- Архітектура: Feedforward Neural Network
- Функція активації: ReLU
- Оптимізатор: Adam
- Функція втрат: CrossEntropyLoss

---

## 🎯 Результати навчання

### Процес завантаження датасету
```
Downloading https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
100%|██████████| 9.91M/9.91M [00:00<00:00, 16.3MB/s]
Extracting ./data/MNIST/raw/train-images-idx3-ubyte.gz to ./data/MNIST/raw

Downloading https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
100%|██████████| 28.9k/28.9k [00:00<00:00, 498kB/s]
Extracting ./data/MNIST/raw/train-labels-idx1-ubyte.gz to ./data/MNIST/raw

Downloading https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
100%|██████████| 1.65M/1.65M [00:00<00:00, 4.50MB/s]
Extracting ./data/MNIST/raw/t10k-images-idx3-ubyte.gz to ./data/MNIST/raw

Downloading https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
100%|██████████| 4.54k/4.54k [00:00<00:00, 4.85MB/s]
Extracting ./data/MNIST/raw/t10k-labels-idx1-ubyte.gz to ./data/MNIST/raw
```

### Навчання моделі (10 епох)
```
Epoch [1/10], Loss: 1.7131
Epoch [2/10], Loss: 1.5614
Epoch [3/10], Loss: 1.5338
Epoch [4/10], Loss: 1.5221
Epoch [5/10], Loss: 1.5150
Epoch [6/10], Loss: 1.5089
Epoch [7/10], Loss: 1.5055
Epoch [8/10], Loss: 1.5017
Epoch [9/10], Loss: 1.5005
Epoch [10/10], Loss: 1.4975
```

**Динаміка зниження втрат:**
- Початкова втрата (Epoch 1): 1.7131
- Фінальна втрата (Epoch 10): 1.4975
- Зменшення втрат: ~12.6%

### Фінальні результати
```
Accuracy on test set: 96.23%
```

### Confusion Matrix
```
[[ 969    1    0    0    0    8    1    1    0    0]   ← Цифра 0
 [   0 1117    4    3    0    3    2    1    5    0]   ← Цифра 1
 [  10    1  999    1   10    2    2    4    3    0]   ← Цифра 2
 [   1    0   14  955    0   25    0    9    6    0]   ← Цифра 3
 [   1    0    4    0  950    1    3    2    0   21]   ← Цифра 4
 [   2    1    1    3    1  872    6    1    4    1]   ← Цифра 5
 [  10    3    1    1    8   12  914    3    6    0]   ← Цифра 6
 [   2    6   18    2    1    1    0  995    0    3]   ← Цифра 7
 [   6    1    9    4    8   21    1   10  912    2]   ← Цифра 8
 [   5    2    1   10   13   17    0   13    8  940]]  ← Цифра 9
```

**Аналіз Confusion Matrix:**
- Найкраще розпізнавання: **Цифра 1** (1117/1135 = 98.4%)
- Найгірше розпізнавання: **Цифра 5** (872/892 = 97.8%)
- Найчастіші помилки:
  - Цифра 3 плутається з 5 (25 випадків)
  - Цифра 8 плутається з 5 (21 випадок)
  - Цифра 9 плутається з 4 (13 випадків)

---

## 🏗️ Архітектура нейронної мережі

```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),              # 28×28 → 784 нейронів
            nn.Linear(28 * 28, 128),   # Повнозв'язний шар: 784 → 128
            nn.ReLU(),                 # Функція активації ReLU
            nn.Linear(128, 64),        # Повнозв'язний шар: 128 → 64
            nn.ReLU(),                 # Функція активації ReLU
            nn.Linear(64, 10),         # Вихідний шар: 64 → 10 класів
            nn.Softmax(dim=1)          # Softmax для ймовірностей
        )
```

### Опис шарів:
1. **Flatten:** Перетворює зображення 28×28 в одновимірний вектор з 784 елементів
2. **Linear(784, 128):** Перший повнозв'язний шар зі 128 нейронами
3. **ReLU:** Функція активації ReLU для нелінійності
4. **Linear(128, 64):** Другий повнозв'язний шар з 64 нейронами
5. **ReLU:** Функція активації ReLU
6. **Linear(64, 10):** Вихідний шар з 10 нейронами (для 10 класів цифр)
7. **Softmax:** Перетворює вихідні значення в ймовірності (сума = 1)

### Загальна кількість параметрів:
- Layer 1: 784 × 128 + 128 = **100,480**
- Layer 2: 128 × 64 + 64 = **8,256**
- Layer 3: 64 × 10 + 10 = **650**
- **Всього: 109,386 параметрів**

---

## ⚙️ Гіперпараметри

| Параметр | Значення |
|----------|----------|
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Number of Epochs | 10 |
| Train Dataset Size | 60,000 |
| Test Dataset Size | 10,000 |

---

## 📊 Візуалізація

### 1. Графік зниження втрат (Training Loss)
Проект генерує графік, який показує динаміку зменшення функції втрат протягом 10 епох навчання.

### 2. Візуалізація передбачень
Показує 6 випадкових зображень з тестового набору з передбаченими мітками:
- Зображення відображається в градаціях сірого
- Над кожним зображенням показана передбачена цифра

---

## 🚀 Встановлення та запуск

### Вимоги
```bash
Python 3.7+
PyTorch 1.8+
torchvision
matplotlib
numpy
scikit-learn
```

### Встановлення залежностей
```bash
pip install torch torchvision matplotlib numpy scikit-learn
```

### Запуск проекту

#### Варіант 1: Google Colab
1. Завантажте `r_d_2.ipynb` в Google Colab
2. Запустіть всі комірки (Runtime → Run all)

#### Варіант 2: Jupyter Notebook (локально)
```bash
# Встановіть Jupyter Notebook
pip install jupyter

# Запустіть Jupyter
jupyter notebook

# Відкрийте r_d_2.ipynb та запустіть комірки
```

#### Варіант 3: Python скрипт
Можна конвертувати notebook в Python скрипт:
```bash
jupyter nbconvert --to script r_d_2.ipynb
python r_d_2.py
```

---

## 📁 Структура проекту

```
2/
├── r_d_2.ipynb          # Jupyter notebook з кодом навчання
├── README.md            # Ця документація
├── data/                # Папка для датасету MNIST (створюється автоматично)
│   └── MNIST/
│       └── raw/         # Завантажені файли MNIST
├── 0.jpg, 1.jpg, 2.jpg  # Зображення прикладів цифр
├── Screnn-2.jpg         # Скріншот результатів
├── Screnn-3.jpg         # Скріншот confusion matrix
└── Screnn-4.jpg         # Скріншот візуалізації
```

---

## 🔬 Технічні деталі

### Нормалізація даних
```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
```
- Зображення конвертуються в тензори
- Нормалізація: (x - 0.5) / 0.5 → значення в діапазоні [-1, 1]

### Процес навчання
```python
for epoch in range(num_epochs):
    for images, labels in train_loader:
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

1. **Forward pass:** Передача даних через мережу
2. **Loss calculation:** Обчислення функції втрат
3. **Backward pass:** Обчислення градієнтів (зворотне поширення)
4. **Update weights:** Оновлення ваг за допомогою оптимізатора Adam

### Процес тестування
```python
model.eval()  # Режим оцінки (вимикає dropout, batch norm тощо)
with torch.no_grad():  # Вимикає обчислення градієнтів
    for images, labels in test_loader:
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
```

---

## 📈 Можливості покращення

### 1. Збільшення точності
- Додати більше шарів (Deep Neural Network)
- Використати Convolutional Neural Network (CNN)
- Застосувати data augmentation
- Збільшити кількість епох навчання

### 2. Оптимізація
- Використати learning rate scheduler
- Застосувати dropout для регуляризації
- Використати batch normalization
- Експериментувати з різними архітектурами

### 3. Візуалізація
- Додати графік точності по епохах
- Візуалізувати неправильно класифіковані зображення
- Створити heatmap confusion matrix

### 4. Розгортання
- Зберегти навчену модель:
```python
torch.save(model.state_dict(), 'mnist_model.pth')
```
- Створити REST API для передбачень
- Створити веб-інтерфейс для тестування

---

## 📚 Додаткові ресурси

### Датасет MNIST
- **Назва:** Modified National Institute of Standards and Technology
- **Розмір:** 70,000 зображень (60,000 train + 10,000 test)
- **Формат:** Grayscale 28×28 пікселів
- **Класи:** 10 (цифри від 0 до 9)
- **Джерело:** http://yann.lecun.com/exdb/mnist/

### PyTorch Documentation
- Official website: https://pytorch.org/
- Tutorials: https://pytorch.org/tutorials/
- API Reference: https://pytorch.org/docs/

---

## 🎓 Висновки

Проект успішно демонструє:
1. ✅ Завантаження та підготовку датасету MNIST
2. ✅ Побудову повнозв'язної нейронної мережі
3. ✅ Навчання моделі з досягненням точності **96.23%**
4. ✅ Оцінку моделі з використанням Confusion Matrix
5. ✅ Візуалізацію результатів та передбачень

Модель показує високу точність розпізнавання рукописних цифр і може бути використана як базовий приклад для вивчення нейронних мереж та класифікації зображень.

---

**Дата створення:** Листопад 2024
**Версія:** 1.0
**Ліцензія:** MIT
