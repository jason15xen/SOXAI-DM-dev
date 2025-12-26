import torch
import pandas as pd
from torch import nn

class SequenceClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout_rate=0.3):
        super(SequenceClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            dropout=dropout_rate,   # dropout between LSTM layers (if num_layers > 1)
            num_layers=1            
        )
        self.dropout = nn.Dropout(p=dropout_rate)  # external dropout before classification
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        hidden = hidden.squeeze(0)  # shape: (batch, hidden_size)
        hidden = self.dropout(hidden) 
        out = self.classifier(hidden)  # shape: (batch, num_classes)
        return out
    
def run_AHI_LSTM(df_cluster: pd.DataFrame):
    '''
    Loads and runs the saved LSTM model for AHI classification.
    
    Args:
        df_cluster (pd.DataFrame): Dataframe with sleep data (SpO2 and event count).
        
    Returns:
        AHI_class (int) : The predicted AHI class.
    '''
    
    features = [ 'mean', 'cnt'] # mean SpO2 + event count
    # classes = {0: "Normal", 1: "Mild", 2: "Moderate", 3: "Severe"} # For reference
    AHI_class = 0 # default
    
    # Preprocessing
    # Remove NaN and None
    df_eval = df_cluster[features].fillna(0)
    
    # Load model
    device = 'cpu'
    model = SequenceClassifier(
                    input_size=len(features),
                    hidden_size=256,
                    num_classes=4  
                    ).to(device)
    
    model_path = 'SOXAI_SDK/util/AHI_model.pth'
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)

    # Apply model
    x = torch.tensor(df_eval.values, dtype=torch.float32) 
    x = x.unsqueeze(0).to(device) 
    
    with torch.no_grad():
        output = model(x)  
        AHI_class = output.argmax(dim=1).item()
        # probabilities = torch.softmax(output, dim=1).cpu().numpy()
        
    return AHI_class