import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def load_data():
    try:
        train_df = pd.read_csv('training.csv', sep='\t')
        if len(train_df.columns) < 2:
            train_df = pd.read_csv('training.csv', sep=',')
    except:
        train_df = pd.read_csv('training.csv')
    test_df = pd.read_csv('test.csv')
    idlookup = pd.read_csv('IdLookupTable.csv')
    return train_df, test_df, idlookup

def clean_dataset(df):
    """
    画像のサイズが 96x96 (9216ピクセル) でない行を削除する関数
    """
    initial_len = len(df)
    df = df.dropna(subset=['Image'])
    
    def is_valid_shape(img_str):
        try:
            if not isinstance(img_str, str): return False
            arr = np.fromstring(img_str, sep=' ')
            return arr.shape[0] == 9216
        except:
            return False

    valid_mask = df['Image'].apply(is_valid_shape)
    df_clean = df[valid_mask].copy() 
    
    dropped_count = initial_len - len(df_clean)
    if dropped_count > 0:
        print(f"警告: {dropped_count} 行の壊れた画像データを除外しました。")
    else:
        print("データセットは正常です。")      
    return df_clean

def string_to_array(image_series):
    image_list = []
    for img_str in image_series:
        img_array = np.fromstring(img_str, sep=' ')
        image_list.append(img_array)
    X = np.array(image_list)
    X = X.reshape(-1, 96, 96, 1).transpose(0, 3, 1, 2)
    X = X.astype('float32') / 255.0 # 正規化
    return X

class FaceKeypointsDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        else:
            return self.X[idx]

class CNN(nn.Module):
    def __init__(self, num_outputs):
        super(CNN, self).__init__()
        
        # Conv Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.1)
        
        # Conv Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.2)
        
     
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.3)
        
        self.flatten_size = 128 * 12 * 12
        
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_outputs)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.dropout1(x)
        x = self.pool2(torch.relu(self.conv2(x)))
        x = self.dropout2(x)
        x = self.pool3(torch.relu(self.conv3(x)))
        x = self.dropout3(x)
        
        x = x.view(-1, self.flatten_size)
        x = torch.relu(self.fc1(x))
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

def train_model(X_train, y_train, num_outputs, epochs=30, batch_size=64):
    model = CNN(num_outputs).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    dataset = FaceKeypointsDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
        
        epoch_loss = running_loss / len(dataset)
        
        if (epoch + 1) % 1 == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}")
            
    return model

print("データを読み込んでいます...")
train_df, test_df, idlookup = load_data()
train_df = clean_dataset(train_df)

# 特徴量グループの定義
feature_groups = [
    ['left_eye_center_x', 'left_eye_center_y', 'right_eye_center_x', 'right_eye_center_y'],
    ['nose_tip_x', 'nose_tip_y'],
    ['mouth_left_corner_x', 'mouth_left_corner_y', 'mouth_right_corner_x', 'mouth_right_corner_y', 'mouth_center_top_lip_x', 'mouth_center_top_lip_y'],
    ['mouth_center_bottom_lip_x', 'mouth_center_bottom_lip_y'],
    ['left_eye_inner_corner_x', 'left_eye_inner_corner_y', 'right_eye_inner_corner_x', 'right_eye_inner_corner_y', 'left_eye_outer_corner_x', 'left_eye_outer_corner_y', 'right_eye_outer_corner_x', 'right_eye_outer_corner_y'],
    ['left_eyebrow_inner_end_x', 'left_eyebrow_inner_end_y', 'right_eyebrow_inner_end_x', 'right_eyebrow_inner_end_y', 'left_eyebrow_outer_end_x', 'left_eyebrow_outer_end_y', 'right_eyebrow_outer_end_x', 'right_eyebrow_outer_end_y']
]

models = []

print("\n学習を開始します（PyTorch）...")

for i, features in enumerate(feature_groups):
    print(f"\n--- Model {i+1}/{len(feature_groups)} Training ({len(features)} outputs) ---")
    valid_data = train_df.dropna(subset=features)
    X_train_np = string_to_array(valid_data['Image'])
    try:
        y_train_np = valid_data[features].values.astype('float32')
    except ValueError as e:
        raise e
    
    model = train_model(X_train_np, y_train_np, num_outputs=len(features), epochs=30)
    models.append(model)

print("\nテストデータの予測を開始します...")
X_test_np = string_to_array(test_df['Image'])
test_dataset = FaceKeypointsDataset(X_test_np)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

predictions_dict = {}

with torch.no_grad():
    for i, features in enumerate(feature_groups):
        model = models[i]
        model.eval()
        
        all_preds = []
        for inputs in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_preds.append(outputs.cpu().numpy())
        
        pred_concat = np.vstack(all_preds)
        
        for j, feature_name in enumerate(features):
            predictions_dict[feature_name] = pred_concat[:, j]

# (5) 提出ファイル作成
row_ids = idlookup['RowId']
image_ids = idlookup['ImageId'] - 1
feature_names = idlookup['FeatureName']

locations = []
for img_id, feature in zip(image_ids, feature_names):
    if feature in predictions_dict:
        val = predictions_dict[feature][img_id]
        # 画面外に行かないようクリッピング
        val = max(0, min(96, val))
        locations.append(val)
    else:
        locations.append(0)

submission = pd.DataFrame({'RowId': row_ids, 'Location': locations})
submission.to_csv('submission_pytorch.csv', index=False)

print("\n完了！ 'submission_pytorch.csv' が作成されました。")