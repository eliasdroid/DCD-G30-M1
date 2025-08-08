import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff



def interactive_scatter_plot(df, x_col, y_col, color_col=None, size_col=None, 
                           title=None, hover_data=None, template='plotly_white'):
    """
    Creates an interactive scatter plot with customizable features.
    
    Args:
        df: DataFrame
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        color_col: Column name for color coding (optional)
        size_col: Column name for point size (optional)
        title: Plot title
        hover_data: List of columns to show in hover tooltip
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = px.scatter(
        df, 
        x=x_col, 
        y=y_col,
        color=color_col,
        size=size_col,
        hover_data=hover_data,
        title=title,
        template=template
    )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=600
    )
    
    return fig

def interactive_multivariate_histogram(df, columns, bins=30, color_col=None, 
                                      title=None, template='plotly_white', barmode='overlay', opacity=0.7):
    """
    Creates an interactive histogram for multivariate analysis, allowing comparison of distributions
    for multiple columns in the same plot.

    Args:
        df: DataFrame
        columns: List of column names to plot histograms for
        bins: Number of bins
        color_col: Column name for color coding (optional, used for grouping within each variable)
        title: Plot title
        template: Plotly template style
        barmode: 'overlay' or 'group' for bar display mode
        opacity: Opacity of the histogram bars

    Returns:
        plotly.graph_objects.Figure
    """
    fig = go.Figure()
    colors = px.colors.qualitative.Plotly

    if color_col is not None:
        # For each variable, plot a histogram for each group in color_col
        for i, col in enumerate(columns):
            unique_groups = df[color_col].dropna().unique()
            for j, group in enumerate(unique_groups):
                group_df = df[df[color_col] == group]
                fig.add_trace(
                    go.Histogram(
                        x=group_df[col],
                        name=f"{col} - {group}",
                        nbinsx=bins,
                        opacity=opacity,
                        marker_color=colors[(i * len(unique_groups) + j) % len(colors)],
                        legendgroup=f"{col}-{group}",
                        showlegend=True
                    )
                )
    else:
        # Plot each variable as a separate histogram
        for i, col in enumerate(columns):
            fig.add_trace(
                go.Histogram(
                    x=df[col],
                    name=col,
                    nbinsx=bins,
                    opacity=opacity,
                    marker_color=colors[i % len(colors)],
                    legendgroup=col,
                    showlegend=True
                )
            )

    fig.update_layout(
        barmode=barmode,
        title=title or "Multivariate Histogram",
        template=template,
        title_x=0.5,
        showlegend=True,
        height=500
    )
    fig.update_traces(marker_line_width=1, marker_line_color="white")
    return fig

def interactive_histogram(df, column, bins=30, color_col=None, 
                         title=None, template='plotly_white'):
    """
    Creates an interactive histogram with optional color coding.
    
    Args:
        df: DataFrame
        column: Column name to plot
        bins: Number of bins
        color_col: Column name for color coding (optional)
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = px.histogram(
        df,
        x=column,
        color=color_col,
        nbins=bins,
        title=title,
        template=template,
        marginal="box"  # Add box plot on the side
    )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=500
    )
    
    return fig


def interactive_box_plot(df, x_col, y_col, color_col=None, 
                        title=None, template='plotly_white'):
    """
    Creates an interactive box plot.
    
    Args:
        df: DataFrame
        x_col: Column name for x-axis (categorical)
        y_col: Column name for y-axis (numeric)
        color_col: Column name for color coding (optional)
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        title=title,
        template=template
    )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=500
    )
    
    return fig


def interactive_correlation_heatmap(df, method='pearson', title=None, 
                                   template='plotly_white', figsize=(800, 600)):
    """
    Creates an interactive correlation heatmap.
    
    Args:
        df: DataFrame with numeric columns
        method: Correlation method ('pearson', 'spearman', 'kendall')
        title: Plot title
        template: Plotly template style
        figsize: Tuple of (width, height)
    
    Returns:
        plotly.graph_objects.Figure
    """
    # Calculate correlation matrix
    corr_matrix = df.corr(method=method)
    
    # Create heatmap
    fig = px.imshow(
        corr_matrix,
        aspect="auto",
        title=title,
        template=template,
        color_continuous_scale='RdBu_r'
    )
    
    fig.update_layout(
        title_x=0.5,
        width=figsize[0],
        height=figsize[1]
    )
    
    return fig

def interactive_num_car_correlation_heatmap(df, title='Correlation Matrix (Numeric + Encoded Ordinals)', template='plotly_white', figsize=(800, 600)):
    """
    Plots an interactive heatmap of the correlation matrix for numeric and encoded ordinal columns in the DataFrame using plotly express.

    Args:
        df (pd.DataFrame): The input DataFrame.
        title (str): Title of the plot.
        template (str): Plotly template style.
        figsize (tuple): (width, height) of the figure in pixels.

    Returns:
        plotly.graph_objects.Figure
    """
    import plotly.express as px

    numeric_plus_encoded = df.select_dtypes(include=['int64', 'float64'])
    correlation_matrix = numeric_plus_encoded.corr()

    fig = px.imshow(
        correlation_matrix,
        aspect="auto",
        title=title,
        template=template,
        color_continuous_scale='RdBu_r',
        width=figsize[0],
        height=figsize[1],
        text_auto='.2f'
    )
    fig.update_layout(title_x=0.5)
    return fig




def interactive_bar_plot(df, x_col, y_col, color_col=None, orientation='v',
                        title=None, template='plotly_white',color_discrete_sequence=["orange", "red"]):
    """
    Creates an interactive bar plot.
    
    Args:
        df: DataFrame
        x_col: Column name for x-axis
        y_col: Column name for y-axis (count if None)
        color_col: Column name for color coding (optional)
        orientation: 'v' for vertical, 'h' for horizontal
        title: Plot title
        template: Plotly template style
        color_discrete_sequence: Color sequence
    
    Returns:
        plotly.graph_objects.Figure
    """
    if y_col is None:
        # Count plot
        fig = px.bar(
            df,
            x=x_col,
            color=color_col,
            title=title,
            template=template,
            orientation=orientation,
            color_discrete_sequence=color_discrete_sequence
        )
    else:
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title,
            template=template,
            orientation=orientation,color_discrete_sequence=color_discrete_sequence
        )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=500
    )
    
    return fig


def interactive_line_plot(df, x_col, y_col, color_col=None, 
                         title=None, template='plotly_white'):
    """
    Creates an interactive line plot.
    
    Args:
        df: DataFrame
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        color_col: Column name for color coding (optional)
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        title=title,
        template=template
    )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=500
    )
    
    return fig


def interactive_violin_plot(df, x_col, y_col, color_col=None, 
                           title=None, template='plotly_white'):
    """
    Creates an interactive violin plot.
    
    Args:
        df: DataFrame
        x_col: Column name for x-axis (categorical)
        y_col: Column name for y-axis (numeric)
        color_col: Column name for color coding (optional)
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = px.violin(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        title=title,
        template=template,
        box=True  # Add box plot inside violin
    )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=500
    )
    
    return fig


def interactive_3d_scatter(df, x_col, y_col, z_col, color_col=None, 
                          size_col=None, title=None, template='plotly_white'):
    """
    Creates an interactive 3D scatter plot.
    
    Args:
        df: DataFrame
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        z_col: Column name for z-axis
        color_col: Column name for color coding (optional)
        size_col: Column name for point size (optional)
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = px.scatter_3d(
        df,
        x=x_col,
        y=y_col,
        z=z_col,
        color=color_col,
        size=size_col,
        title=title,
        template=template
    )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=600
    )
    
    return fig


def interactive_subplots(df, plot_configs, rows=2, cols=2, 
                        title=None, template='plotly_white'):
    """
    Creates multiple interactive subplots.
    
    Args:
        df: DataFrame
        plot_configs: List of dictionaries with plot configurations
        rows: Number of rows
        cols: Number of columns
        title: Overall title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    fig = make_subplots(
        rows=rows, 
        cols=cols,
        subplot_titles=[config.get('title', '') for config in plot_configs]
    )
    
    for i, config in enumerate(plot_configs):
        row = (i // cols) + 1
        col = (i % cols) + 1
        
        plot_type = config.get('type', 'scatter')
        
        if plot_type == 'scatter':
            fig.add_trace(
                go.Scatter(
                    x=df[config['x_col']],
                    y=df[config['y_col']],
                    mode='markers',
                    name=config.get('name', f'Plot {i+1}'),
                    marker=dict(color=df[config['color_col']] if 'color_col' in config else None)
                ),
                row=row, col=col
            )
        elif plot_type == 'histogram':
            fig.add_trace(
                go.Histogram(
                    x=df[config['x_col']],
                    name=config.get('name', f'Plot {i+1}')
                ),
                row=row, col=col
            )
        elif plot_type == 'box':
            fig.add_trace(
                go.Box(
                    x=df[config['x_col']],
                    y=df[config['y_col']],
                    name=config.get('name', f'Plot {i+1}')
                ),
                row=row, col=col
            )
    
    fig.update_layout(
        title=title,
        title_x=0.5,
        template=template,
        height=300 * rows,
        showlegend=False
    )
    
    return fig


def interactive_missing_values_plot(df, title=None, template='plotly_white'):
    """
    Creates an interactive visualization of missing values.
    
    Args:
        df: DataFrame
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """   
    # Only consider columns with missing values > 0
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    if missing_data.empty:
        # No missing values, return an empty figure with a message
        fig = go.Figure()
        fig.add_annotation(
            text="No columns with missing values.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18)
        )
        fig.update_layout(
            title=title or "Missing Values by Column",
            template=template,
            height=400
        )
        return fig

    missing_percent = (missing_data / len(df)) * 100

    # Create DataFrame for plotting
    missing_df = pd.DataFrame({
        'Column': missing_data.index,
        'Missing_Count': missing_data.values,
        'Missing_Percent': missing_percent.values
    }).sort_values('Missing_Percent', ascending=True)

    fig = px.bar(
        missing_df,
        x='Missing_Percent',
        y='Column',
        orientation='h',
        title=title or 'Missing Values by Column',
        template=template,
        text='Missing_Percent',
        color_discrete_sequence=["orange", "red"]
    )

    fig.update_layout(
        title_x=0.5,
        xaxis_title='Missing Values (%)',
        yaxis_title='Columns',
        height=max(400, len(missing_df) * 20)
    )

    return fig


def _fix_numpy_bool_for_imshow():
    """
    Patch numpy.bool to bool if missing, for compatibility with plotly express imshow.
    """
    if not hasattr(np, 'bool'):
        np.bool = bool

_fix_numpy_bool_for_imshow()

def interactive_missing_values_heatmap(df, title=None, template='plotly_white'):
    # Set x axis as columns and y axis as missing values count
    # Create a heatmap where x-axis is columns, y-axis is a single row showing missing counts
    """
    Creates an interactive heatmap to visualize missing values in the DataFrame.

    Args:
        df: DataFrame
        title: Plot title
        template: Plotly template style

    Returns:
        plotly.graph_objects.Figure
    """

    missing_counts = df.isnull().sum()
    if (missing_counts == 0).all():
        fig = go.Figure()
        fig.add_annotation(
            text="No missing values in the DataFrame.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18)
        )
        fig.update_layout(
            title=title or "Missing Values Heatmap",
            template=template,
            height=400
        )
        return fig
    missing_counts = missing_counts.sort_values(ascending=False)
    heatmap_z = [missing_counts.values]  # 2D array with one row
    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_z,
            x=missing_counts.index,
            y=["Missing Count"],
            colorscale="Oranges",
            colorbar=dict(title="Missing Count"),
            text=missing_counts.values,
            hovertemplate="Column: %{x}<br>Missing Count: %{z}<extra></extra>",
            showscale=True
        )
    )
    fig.update_layout(
        title=title or "Missing Values Heatmap by Column",
        template=template,
        xaxis_title="Columns",
        yaxis_title="",
        yaxis=dict(showticklabels=False),
        height=400
    )
    return fig

def interactive_distribution_comparison(df, column, group_col=None, 
                                      plot_type='histogram', title=None, 
                                      template='plotly_white'):
    """
    Creates an interactive distribution comparison plot.
    
    Args:
        df: DataFrame
        column: Column name to plot
        group_col: Column name for grouping (optional)
        plot_type: 'histogram', 'box', or 'violin'
        title: Plot title
        template: Plotly template style
    
    Returns:
        plotly.graph_objects.Figure
    """
    if plot_type == 'histogram':
        fig = px.histogram(
            df,
            x=column,
            color=group_col,
            title=title,
            template=template,
            marginal="box"
        )
    elif plot_type == 'box':
        fig = px.box(
            df,
            x=group_col,
            y=column,
            title=title,
            template=template
        )
    elif plot_type == 'violin':
        fig = px.violin(
            df,
            x=group_col,
            y=column,
            title=title,
            template=template,
            box=True
        )
    
    fig.update_layout(
        title_x=0.5,
        showlegend=True,
        height=500
    )
    
    return fig


def show_interactive_plot(fig, show=True, save_path=None):
    """
    Displays or saves an interactive plot.
    
    Args:
        fig: Plotly figure object
        show: Whether to display the plot
        save_path: Path to save the plot as HTML file
    """
    if save_path:
        fig.write_html(save_path)
        print(f"Plot saved to: {save_path}")
    
    if show:
        fig.show()
    
    return fig 

def interactive_pca_projection(X_pca, target, y, title='PCA Projection (2D)', target_label=None, show=True, save_path=None):
    """
    Plots a 2D PCA projection using Plotly Express.

    Args:
        X_pca (np.ndarray or pd.DataFrame): 2D array or DataFrame with shape (n_samples, 2) for PCA components.
        target (str): Name of the column to use for coloring (will be added to the PCA DataFrame).
        y (pd.Series or np.ndarray): Target or categorical variable for coloring (values for the 'target' column).
        title (str): Title of the plot.
        target_label (str or None): Label for the color legend (optional).
        show (bool): Whether to display the plot.
        save_path (str or None): If provided, saves the plot as an HTML file to this path.

    Returns:
        plotly.graph_objects.Figure: The generated figure.
    """


    df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    df_pca[target] = y.values if hasattr(y, 'values') else y

    fig = px.scatter(
        df_pca, 
        x='PC1', 
        y='PC2', 
        color=target,
        title=title,
        labels={target: target_label}
    )

    if save_path:
        fig.write_image(save_path)
        #fig.write_html(save_path)
        print(f"Plot saved to: {save_path}")

    if show:
        fig.show()

    return fig
