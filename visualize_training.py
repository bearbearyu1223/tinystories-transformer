#!/usr/bin/env python3
"""
Generate training progress visualizations from log files.
"""

import re
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

def parse_log_file(log_path):
    """Parse a training log file and extract metrics."""
    iterations = []
    train_losses = []
    val_losses = []
    perplexities = []
    learning_rates = []

    with open(log_path, 'r') as f:
        lines = f.readlines()

    current_iter = None
    for line in lines:
        # Extract evaluation metrics
        if '[Iteration' in line and 'Evaluating' in line:
            match = re.search(r'\[Iteration (\d+)\]', line)
            if match:
                current_iter = int(match.group(1))

        # Extract train loss from evaluation
        if 'Train loss:' in line and current_iter is not None:
            match = re.search(r'Train loss:\s+([\d.]+)', line)
            if match:
                iterations.append(current_iter)
                train_losses.append(float(match.group(1)))

        # Extract val loss
        if 'Val loss:' in line and current_iter is not None:
            match = re.search(r'Val loss:\s+([\d.]+)', line)
            if match:
                val_losses.append(float(match.group(1)))

        # Extract perplexity
        if 'Perplexity:' in line and current_iter is not None:
            match = re.search(r'Perplexity:\s+([\d.]+)', line)
            if match:
                perplexities.append(float(match.group(1)))
                current_iter = None  # Reset after getting all metrics for this iteration

        # Extract learning rate from training logs
        if re.search(r'\[\s*\d+/\d+\].*lr:', line):
            match = re.search(r'lr:\s+([\d.e+-]+)', line)
            if match:
                learning_rates.append(float(match.group(1)))

    return {
        'iterations': iterations,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'perplexities': perplexities,
        'learning_rates': learning_rates
    }


def create_visualizations():
    """Create all training visualizations."""
    logs_dir = Path('logs')

    # Define log files with shorter labels
    configs = {
        'quicktest': {
            'log': 'quicktest_training_20251116_122718.log',
            'label': 'Quicktest (10, 2K)',
            'full_title': 'Quicktest: 10 iters, 2K vocab',
            'color': '#1f77b4'
        },
        'test': {
            'log': 'test_training_20251116_122750.log',
            'label': 'Test (1K, 5K)',
            'full_title': 'Test: 1K iters, 5K vocab',
            'color': '#ff7f0e'
        },
        'tinystories': {
            'log': 'tinystories_training_20251115_160126.log',
            'label': 'Full (20K, 10K)',
            'full_title': 'Full: 20K iters, 10K vocab',
            'color': '#2ca02c'
        }
    }

    # Parse all logs
    data = {}
    for name, config in configs.items():
        log_path = logs_dir / config['log']
        if log_path.exists():
            data[name] = parse_log_file(log_path)
            data[name]['config'] = config

    # ===== IMPROVED COMPARISON FIGURE =====
    # Create 2x2 figure layout
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Training TinyStories Transformer Under Different Budgets',
                 fontsize=18, fontweight='bold')

    from matplotlib.lines import Line2D

    # (1,1) Training Loss
    ax = axes[0, 0]
    for name, metrics in data.items():
        if metrics['iterations']:
            color = metrics['config']['color']
            label = metrics['config']['label']

            ax.plot(metrics['iterations'], metrics['train_losses'],
                   color=color, linewidth=2.5, label=label, alpha=0.9)

    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Training Loss', fontsize=14, fontweight='bold')
    ax.set_title('Training Loss', fontsize=15, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.2, linewidth=0.8)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.95, edgecolor='gray')

    # (1,2) Validation Loss
    ax = axes[0, 1]
    for name, metrics in data.items():
        if metrics['iterations']:
            color = metrics['config']['color']
            label = metrics['config']['label']

            ax.plot(metrics['iterations'], metrics['val_losses'],
                   color=color, linewidth=2.5, label=label, alpha=0.9)

    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Validation Loss', fontsize=14, fontweight='bold')
    ax.set_title('Validation Loss', fontsize=15, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.2, linewidth=0.8)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.95, edgecolor='gray')

    # (2,1) Perplexity
    ax = axes[1, 0]
    for name, metrics in data.items():
        if metrics['iterations']:
            color = metrics['config']['color']
            label = metrics['config']['label']

            ax.plot(metrics['iterations'], metrics['perplexities'],
                   color=color, linewidth=2.5, marker='o',
                   markersize=5, alpha=0.9, label=label)

            # Annotate final perplexity
            if metrics['perplexities']:
                final_ppl = metrics['perplexities'][-1]
                final_iter = metrics['iterations'][-1]
                ax.annotate(f'{final_ppl:.1f}',
                          xy=(final_iter, final_ppl),
                          xytext=(10, 0), textcoords='offset points',
                          fontsize=10, fontweight='bold',
                          color=color)

    ax.set_yscale('log')
    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Perplexity (log scale)', fontsize=14, fontweight='bold')
    ax.set_title('Model Perplexity', fontsize=15, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.2, linewidth=0.8)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.95, edgecolor='gray')

    # (2,2) Final Metrics Comparison
    ax = axes[1, 1]

    # Prepare data for bar chart
    config_names = []
    final_train = []
    final_val = []
    final_ppl = []

    for name in ['quicktest', 'test', 'tinystories']:
        if name in data and data[name]['iterations']:
            metrics = data[name]
            config_names.append(metrics['config']['label'])
            final_train.append(metrics['train_losses'][-1])
            final_val.append(metrics['val_losses'][-1])
            final_ppl.append(metrics['perplexities'][-1])

    x = range(len(config_names))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], final_train, width,
                   label='Final Train Loss', color='#1f77b4', alpha=0.8)
    bars2 = ax.bar([i + width/2 for i in x], final_val, width,
                   label='Final Val Loss', color='#ff7f0e', alpha=0.8)

    ax.set_xlabel('Configuration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Final Loss', fontsize=14, fontweight='bold')
    ax.set_title('Final Loss Comparison', fontsize=15, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(config_names, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2, axis='y', linewidth=0.8)
    ax.tick_params(labelsize=12)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('training_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Generated training_comparison.png")

    # Create individual detailed plots for each config
    for name, metrics in data.items():
        if not metrics['iterations']:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Training Progress: {metrics["config"]["full_title"]}',
                    fontsize=16, fontweight='bold')

        color = metrics['config']['color']

        # Plot 1: Loss curves
        ax = axes[0, 0]
        ax.plot(metrics['iterations'], metrics['train_losses'],
               label='Training Loss', color=color, linewidth=2, marker='o')
        ax.plot(metrics['iterations'], metrics['val_losses'],
               label='Validation Loss', color='red', linewidth=2, marker='s', linestyle='--')
        ax.set_xlabel('Iteration', fontsize=11)
        ax.set_ylabel('Loss', fontsize=11)
        ax.set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 2: Perplexity
        ax = axes[0, 1]
        ax.plot(metrics['iterations'], metrics['perplexities'],
               color=color, linewidth=2, marker='^')
        ax.set_xlabel('Iteration', fontsize=11)
        ax.set_ylabel('Perplexity', fontsize=11)
        ax.set_title('Model Perplexity', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Plot 3: Learning rate schedule
        ax = axes[1, 0]
        if metrics['learning_rates']:
            ax.plot(range(len(metrics['learning_rates'])), metrics['learning_rates'],
                   color=color, linewidth=2)
            ax.set_xlabel('Step', fontsize=11)
            ax.set_ylabel('Learning Rate', fontsize=11)
            ax.set_title('Learning Rate Schedule', fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # Plot 4: Loss improvement
        ax = axes[1, 1]
        if len(metrics['train_losses']) > 1:
            initial_loss = metrics['train_losses'][0]
            final_loss = metrics['train_losses'][-1]
            loss_reduction = initial_loss - final_loss
            loss_reduction_pct = (loss_reduction / initial_loss) * 100

            ax.barh(['Initial', 'Final', 'Reduction'],
                   [initial_loss, final_loss, loss_reduction],
                   color=[color, 'green', 'orange'])
            ax.set_xlabel('Loss', fontsize=11)
            ax.set_title(f'Loss Reduction: {loss_reduction:.2f} ({loss_reduction_pct:.1f}%)',
                        fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        output_file = f'{name}_training_progress.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Generated {output_file}")


def main():
    """Main entry point for visualization script."""
    create_visualizations()
    print("\n✓ All visualizations generated successfully!")


if __name__ == '__main__':
    main()
