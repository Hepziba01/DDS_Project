import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import io

# Define class names for plot labels
CLASS_NAMES_3 = ['Alert', 'Drowsy', 'Yawn']
CLASS_NAMES_2 = ['Open', 'Closed']

def generate_confusion_matrix_plot(y_true, y_pred, model_name):
    """Generates a Seaborn Confusion Matrix heatmap and returns it as a Matplotlib Figure."""
    
    # Determine which class names to use based on the model (2-class for CNN, 3-class for detectors)
    if 'CNN' in model_name:
        class_names = CLASS_NAMES_2
        # Downsample/clip predictions if necessary to match 2 classes
        y_true = np.clip(np.array(y_true).ravel(), 0, 1)
        y_pred = np.clip(np.array(y_pred).ravel(), 0, 1)
    else:
        class_names = CLASS_NAMES_3
        y_true = np.array(y_true).ravel()
        y_pred = np.array(y_pred).ravel()

    # Calculate the confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    
    # Create the Matplotlib Figure
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='g', cmap='Blues', 
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_title(f'CM: {model_name}', fontsize=12)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    
    return fig

def generate_metrics_bar_chart(df):
    """Generates a bar chart comparing core metrics and returns it as a Matplotlib Figure."""
    # Ensure the input DataFrame contains only the metrics and model name
    df_plot = df[['model', 'accuracy', 'precision', 'recall', 'f1_score']].copy()
    df_melted = df_plot.melt(id_vars='model', var_name='Metric', value_name='Score')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='model', y='Score', hue='Metric', data=df_melted, ax=ax, palette='viridis')
    
    ax.set_title('Comparative Model Performance')
    ax.set_ylim(df_melted['Score'].min() * 0.95, 1.0) # Set reasonable y-limit
    ax.tick_params(axis='x', rotation=15)
    
    return fig