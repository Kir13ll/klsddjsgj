import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import os
from torch.utils.data import Dataset, DataLoader, random_split

import numpy as np
import torchvision
import tqdm

import matplotlib
import numpy
import PIL
import re  
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pymorphy2
import os
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw;

device = 'cuda' if torch.cuda.is_available() else 'cpu'
morph = pymorphy2.MorphAnalyzer()
r2 = []
def genereta_jpg(path):
    path1 = Path(path[:-4])
    path1.mkdir(parents=True)
    with open(path, 'r', encoding='utf-8') as d:
        r = d.readlines()
        for i in range(0, len(r) - 1):
            iw = r[i][:-2]
            i2 = iw.lower()
            clean_text = re.sub(r'[^\w\s]', '', i2)  
            tokens = word_tokenize(clean_text)
            stop_words = set(stopwords.words('russian'))
            filtered_tokens = [word for word in tokens if word not in stop_words] 
            filtered_tokens = filtered_tokens[0:9]
            r2 = []
            for h in filtered_tokens:
                p = morph.parse(h)[0]
                p.normalized
                r2.append(p[2])
            im = Image.new("RGB", (100, 100), "black")
            g = path[:-4], '\\', str(i), '.jpg'
            g = ''.join(g)
            im.save(g)
            y = 10
            for i in range(0, len(r2)):
                img = Image.open(g)  
                draw = ImageDraw.Draw(img)  
                font = ImageFont.truetype("arial.ttf", 10) 
                draw.text((10, y), r2[i], (255, 255, 255), font=font)  
                y += 10
                img.save(g)
    os.remove(path)

# genereta_jpg(r'C:\Users\exam\Documents\Nazarov\neiro_tests\другое.txt')
# genereta_jpg(r'C:\Users\exam\Documents\Nazarov\neiro_tests\предназначение.txt')
# genereta_jpg(r'C:\Users\exam\Documents\Nazarov\neiro_tests\содержание.txt')
# genereta_jpg(r'C:\Users\exam\Documents\Nazarov\neiro_tests\состоит.txt')
# genereta_jpg(r'C:\Users\exam\Documents\Nazarov\neiro_tests\является.txt')

class cr_dataset(Dataset):
    def __init__(self, path, transforms=None):
        self.path = path
        self.transform = transforms

        self.len_dataset = 0
        self.data_list = []

        for path_dir, dir_list, file_list in os.walk(path):
            print(path_dir, dir_list, file_list)
            if path_dir == path:
                self.classes = dir_list
                self.classes_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
                continue

            cls = path_dir.split('\\')[-1]
            print(cls)
            for name_file in file_list:
                file_path = os.path.join(path_dir, name_file)
                self.data_list.append((file_path, self.classes_to_idx[cls]))
            self.len_dataset += len(file_list)

    def __len__(self):
        return self.len_dataset
    def __getitem__(self, index):
        file_path, target = self.data_list[index]
        sample = np.array(Image.open(file_path))
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target
    

train_data = cr_dataset(r'C:\Users\exam\Documents\Nazarov\neiro_tests')
# img, one_hot_position = train_data[59999]
# cls = train_data.classes[one_hot_position]
# print(f'Класс - ', cls)
# plt.imshow(img, cmap='gray')

train_data, val_data = random_split(train_data, [0.8, 0.2])

print(len(train_data))
train_loader = DataLoader(train_data, batch_size=144, shuffle=True)
val_loader = DataLoader(val_data, batch_size=144, shuffle=False)
# test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

class Model(nn.Module):
    def __init__(self, input, output):
        super().__init__()
        self.layer_1 = nn.Linear(input, 5000)
        self.layer_2 = nn.Linear(5000, output)
        self.dropout = nn.Dropout(0.5)
        self.act = nn.ReLU()
    
    def forward(self, x):
        x = self.layer_1(x.float())
        x = self.act(x)
        x = self.dropout(x)
        out = self.layer_2(x)
        return out
    
model = Model(100*100, 5).to(device)

input = torch.rand([16, 100*100], dtype=torch.float32).to(device)

out = model(input)
print(out.shape)
loss_model = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr = 0.001)
lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5)
data_iter = iter(train_data)
images, labels = next(data_iter)

# 2. Проверяем размерности
# print(f"Размер батча изображений: {images.size()}") # Ожидается: [16, ...]
# print(f"Размер батча меток: {labels.size()}")     # Ожидается: [16]

# 3. Проверка на соответствие
if images.size(0) != labels.size(0):
    print("ОШИБКА: Количество изображений и меток не совпадает прямо в DataLoader!")
EPOCHS = 100
train_loss = []
train_acc = []
val_loss = []
val_acc = []
lr_list = []
best_loss = None
count = 0

for i in range(EPOCHS):
    model.train()
    running_train_loss = []
    true_answer = 0
    train_loop = tqdm.tqdm(train_loader, leave=False)
    for x, targets in train_loop:
        x = x.reshape(-1, 100*100).to(device)
        targets = targets.reshape(-1).to(torch.int32)
        targets = torch.eye(10)[targets].to(device)

        pred = model(x)
        loss = loss_model(pred, targets)

        opt.zero_grad()
        loss.backward()

        opt.step()

        running_train_loss.append(loss.item())
        mean_train_loss = sum(running_train_loss)/len(running_train_loss)
        true_answer += (pred.argmax(dim=1) == targets.argmax(dim=1)).sum().item()
        train_loop.set_description(f'Epoch [{i+1}/{EPOCHS}], train_loss={mean_train_loss:.4f}' )
    
    running_train_acc = true_answer / len(train_data)

    train_loss.append(mean_train_loss)
    train_acc.append(running_train_acc)

    model.eval()
    with torch.no_grad():
        running_val_loss = []
        true_answer = 0
        for x, targets in val_loader:
            x = x.reshape(-1, 100*100).to(device)
            targets = targets.reshape(-1).to(torch.int32)
            targets = torch.eye(10)[targets].to(device)
            pred = model(x)
            loss = loss_model(pred, targets)

            running_val_loss.append(loss.item())
            mean_val_loss = sum(running_val_loss)/len(running_val_loss)

            true_answer += (pred.argmax(dim=1) == targets.argmax(dim=1)).sum().item()

        running_val_acc = true_answer / len(val_data)

        val_loss.append(mean_val_loss)
        val_acc.append(running_val_acc)
    
    lr_scheduler.step(mean_val_loss)
    lr = lr_scheduler._last_lr[0]
    lr_list.append(lr)

    print(f'Epoch [{i+1}/{EPOCHS}], train_loss={mean_train_loss:.4f}, train_acc={running_train_acc:.4f}, val_loss={mean_val_loss:.4f}, val_acc={running_val_acc:.4f}, lr={lr:.4f}')