import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split  # --- NEW: Added for splitting ---
import joblib
import mediapipe.python.solutions as mp_solutions

# Define Graph Connections based on human hand structure
mp_hands = mp_solutions.hands
CONNECTIONS = list(mp_hands.HAND_CONNECTIONS)

class HandGNN(torch.nn.Module):
    def __init__(self, num_classes):
        super(HandGNN, self).__init__()
        self.conv1 = GCNConv(3, 16)
        self.conv2 = GCNConv(16, 32)
        self.fc = torch.nn.Linear(32 * 21, num_classes)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        # Flattens the 21 nodes back into a single vector for the final classification
        x = x.view(-1, 32 * 21) 
        return self.fc(x)

if __name__ == "__main__":
    print("🔄 Loading data (this might take a moment for 500k rows)...")
    
    df = pd.read_csv('my_gestures.csv', low_memory=False)
    
    X = df.drop('target', axis=1).values
    X = X.reshape(-1, 21, 3) 
    
    y = df['target'].astype(str).values 
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    joblib.dump(le, 'label_encoder.pkl')
    
    # --- NEW: Train/Validation Split (80/20) ---
    print("🔀 Splitting data into Training (80%) and Validation (20%) sets...")
    X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Setup Datasets
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    
    # Base connections for a single hand
    edge_index_base = torch.tensor(CONNECTIONS, dtype=torch.long).t().contiguous()
    
    # DataLoaders
    BATCH_SIZE = 1024 
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = HandGNN(len(le.classes_))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    
    print(f"🧠 Training Model on {len(X_train)} samples, Validating on {len(X_val)} samples...")
    print(f"📦 Batch Size: {BATCH_SIZE}")
    
    for epoch in range(35):
        # ==========================================
        # TRAINING PHASE
        # ==========================================
        model.train()
        train_loss = 0
        
        for batch_X, batch_y in train_dataloader:
            B = batch_X.size(0)
            
            x_flat = batch_X.view(-1, 3)
            edge_offset = torch.arange(B, dtype=torch.long).repeat_interleave(edge_index_base.size(1)) * 21
            edge_index_batch = edge_index_base.repeat(1, B) + edge_offset
            batch_vec = torch.arange(B, dtype=torch.long).repeat_interleave(21)
            
            optimizer.zero_grad()
            out = model(x_flat, edge_index_batch, batch_vec)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_dataloader)
        
        # ==========================================
        # VALIDATION PHASE
        # ==========================================
        model.eval()
        val_loss = 0
        correct_preds = 0
        total_preds = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_dataloader:
                B = batch_X.size(0)
                
                # Replicate the batching logic for validation
                x_flat = batch_X.view(-1, 3)
                edge_offset = torch.arange(B, dtype=torch.long).repeat_interleave(edge_index_base.size(1)) * 21
                edge_index_batch = edge_index_base.repeat(1, B) + edge_offset
                batch_vec = torch.arange(B, dtype=torch.long).repeat_interleave(21)
                
                out = model(x_flat, edge_index_batch, batch_vec)
                loss = criterion(out, batch_y)
                val_loss += loss.item()
                
                # Calculate Accuracy
                predictions = out.argmax(dim=1)
                correct_preds += (predictions == batch_y).sum().item()
                total_preds += B
                
        avg_val_loss = val_loss / len(val_dataloader)
        val_accuracy = (correct_preds / total_preds) * 100
        
        # Print metrics every 5 epochs and on the final epoch
        if epoch % 5 == 0 or epoch == 34:
            print(f"Epoch [{epoch:>2}/35] | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | "
                  f"Val Accuracy: {val_accuracy:.2f}%")
            
    torch.save(model.state_dict(), 'hand_gnn_model.pth')
    print("\n✅ Model saved as 'hand_gnn_model.pth'")