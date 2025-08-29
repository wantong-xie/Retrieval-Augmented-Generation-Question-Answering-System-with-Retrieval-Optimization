# SciFact performance data
# data = {
#     "DPR": {"NDCG@10": 0.1852, "Recall@10": 0.2337, "MAP@10": 0.1653, "MRR@10": 0.1790},
#     "DPR+Reranker": {"NDCG@10": 0.4208, "Recall@10": 0.4484, "MAP@10": 0.4068, "MRR@10": 0.4179},
#     "BM25": {"NDCG@10": 0.5314, "Recall@10": 0.6121, "MAP@10": 0.4994, "MRR@10": 0.5263},
#     "BM25+Reranker": {"NDCG@10": 0.6623, "Recall@10": 0.7244, "MAP@10": 0.6355, "MRR@10": 0.6537},
#     "BGE": {"NDCG@10": 0.7120, "Recall@10": 0.7827, "MAP@10": 0.6811, "MRR@10": 0.6959},
#     "BGE+Reranker": {"NDCG@10": 0.7277, "Recall@10": 0.8018, "MAP@10": 0.6961, "MRR@10": 0.7198},
# }
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


sns.set_theme(style="whitegrid")
sns.set_palette("Paired")

# --- Using FIQA performance data ---
data = {
    "DPR": {"NDCG@10": 0.0586, "Recall@10": 0.0776, "MAP@10": 0.0389, "MRR@10": 0.0827},
    "DPR+Reranker": {"NDCG@10": 0.1737, "Recall@10": 0.1935, "MAP@10": 0.1335, "MRR@10": 0.2434},
    "BM25": {"NDCG@10": 0.1550, "Recall@10": 0.1993, "MAP@10": 0.1134, "MRR@10": 0.1929},
    "BM25+Reranker": {"NDCG@10": 0.2784, "Recall@10": 0.3016, "MAP@10": 0.2233, "MRR@10": 0.3791},
    "BGE": {"NDCG@10": 0.4235, "Recall@10": 0.5065, "MAP@10": 0.3400, "MRR@10": 0.5022},
    "BGE+Reranker": {"NDCG@10": 0.4025, "Recall@10": 0.5007, "MAP@10": 0.3135, "MRR@10": 0.4786},
}

def create_grouped_bar_chart(data, dataset="SciFact"):

    rows = []
    for strategy, metrics in data.items():
        for metric, score in metrics.items():
            rows.append({"Strategy": strategy, "Metric": metric, "Score": score})
    
    df = pd.DataFrame(rows)

    # Create the chart
    plt.figure(figsize=(14, 8))
    
    # Draw grouped bar chart with seaborn
    ax = sns.barplot(x="Strategy", y="Score", hue="Metric", data=df)
    
    # Set title and labels
    ax.set_title(f'Retrieval Performance Comparison on {dataset.upper()}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Retrieval Strategy', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0, 0.6)  
    
    # Removed code for displaying value labels
    # for p in ax.patches:
    #     ax.annotate(f'{p.get_height():.4f}',
    #                 (p.get_x() + p.get_width() / 2., p.get_height()),
    #                 ha='center', va='center',
    #                 xytext=(0, 9),
    #                 textcoords='offset points',
    #                 fontsize=9)
    
    # Rotate and format x-axis labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=11)
    
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.3, color="lightgray")
    
    plt.legend(title='Metric', fontsize=10, title_fontsize=11)
    plt.tight_layout()
    
    # Save the chart
    output_filename = f"{dataset.lower()}_grouped_metrics_comparison_no_labels.png"
    plt.savefig(output_filename, dpi=300)
    
    # Show the chart
    plt.show()

if __name__ == "__main__":
    create_grouped_bar_chart(data, dataset="FIQA")

