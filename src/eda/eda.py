import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_distributions(data, features, show: bool = True):
    fig = plt.figure(figsize=(15, 10))
    for i, feature in enumerate(features):
        plt.subplot(3, 3, i + 1)
        sns.histplot(data[feature], kde=True)
        plt.title(f'Distribution of {feature}')
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def calculate_correlations(data, show: bool = True):
    correlation_matrix = data.corr()
    fig = plt.figure(figsize=(12, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Correlation Matrix')
    if show:
        plt.show()
    return correlation_matrix, fig


def analyze_relationships(data, target, show: bool = True):
    fig = plt.figure(figsize=(15, 10))
    for i, feature in enumerate(data.columns[:-1]):  # Assuming the last column is the target
        plt.subplot(3, 3, i + 1)
        sns.boxplot(x=target, y=feature, data=data)
        plt.title(f'Relationship between {feature} and {target}')
    plt.tight_layout()
    if show:
        plt.show()
    return fig