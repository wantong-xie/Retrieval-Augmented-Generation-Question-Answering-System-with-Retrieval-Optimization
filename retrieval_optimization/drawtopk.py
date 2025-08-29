import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# chunk_size=256
data = {
    'rerank_k': [3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7],
    'Metric': ['NDCG', 'Recall', 'MAP', 'MRR'] * 3,
    'Score': [0.6722, 0.7437, 0.6377, 0.6833,
              0.6738, 0.7944, 0.6264, 0.6954,
              0.6703, 0.8163, 0.6161, 0.6984]
}

df = pd.DataFrame(data)


sns.set_theme(style="whitegrid")
sns.set_palette("Paired")


plt.figure(figsize=(14, 8))

# Create the grouped bar chart
ax = sns.barplot(x="rerank_k", y="Score", hue="Metric", data=df)

# Set titles and labels
ax.set_title('Performance Comparison of Rerank_K Values (Chunk Size 256)', fontsize=14, fontweight='bold')
ax.set_xlabel('Rerank_K Value', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_ylim(0.60, 0.85)  


for p in ax.patches:
    ax.annotate(f'{p.get_height():.4f}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center',
                xytext=(0, 9),
                textcoords='offset points',
                fontsize=9)


ax.set_facecolor("white")
ax.grid(True, alpha=0.3, color="lightgray")

# Adjust legend and layout
plt.legend(title='Metric', fontsize=10, title_fontsize=11)
plt.tight_layout()

# Save the plot
plt.savefig('grouped_metrics_comparison_chunk_256.png', dpi=300)


plt.show()
