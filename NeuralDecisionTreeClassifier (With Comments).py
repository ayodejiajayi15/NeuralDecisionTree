import numpy as np  # Import numpy for numerical processing
import matplotlib.pyplot as plt  # Import pyplot to plot graphs
from sklearn.base import BaseEstimator, ClassifierMixin  # Import base classes for creating a custom estimator
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted  # Import functions to validate input and check if the model is fitted
from sklearn.utils.multiclass import unique_labels  # Import function to extract unique labels in dataset
from sklearn.metrics import accuracy_score  # Import function to calculate accuracy of the model's predictions
from tensorflow.keras.models import Sequential  # Import Sequential for building the neural networks
from tensorflow.keras.layers import Dense  # Import Dense layer for building the neural networks
from tensorflow.keras.optimizers import Adam  # Import Adam optimizer for the neural networks
from collections import Counter  # Import Counter to count occurrences of elements
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Set environment variable to suppress TensorFlow logs
import tensorflow as tf  # Import TensorFlow library for neural networks
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)  # Set TensorFlow logging to show only errors

class Node:
    def __init__(self, depth=0):
        self.left = None  # Left child node
        self.right = None  # Right child node
        self.feature_index = None  # Index of the feature used for splitting
        self.threshold = None  # Threshold value for the split
        self.depth = depth  # Depth of the node in the tree
        self.nn_model = None  # Neural network model for this node
        self.is_leaf = False  # Flag to indicate if this is a leaf node

class NeuralDecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, max_depth=15, min_samples_split=2, criterion='gini',
                 hidden_layers=[10], learning_rate=0.01, epochs=100, 
                 activation='relu'):
        self.max_depth = max_depth  # Maximum depth for the Neural Decision Tree
        self.min_samples_split = min_samples_split  # Minimum samples required for a split to occur
        self.criterion = criterion  # Criterion for splitting (gini or entropy)
        self.hidden_layers = hidden_layers  # List of neuron counts for hidden layers of the neural network
        self.learning_rate = learning_rate  # Learning rate for the neural networks
        self.epochs = epochs  # Number of epochs for training the neural networks
        self.activation = activation  # Activation function for the neural networks
        self.root = None  # Root node of the tree
        self.n_classes = None  # Number of unique class labels in the dataset
        self.feature_importances_ = None  # Combined feature importance scores
        self.tree_importance_ = None  # Feature importance based on tree structure
        self.nn_importance_ = None  # Feature importance from neural networks

    def _build_nn(self, input_dim):
        model = Sequential()  # Initialize a sequential neural network model
        # Add the first hidden layer with input dimension
        model.add(Dense(self.hidden_layers[0], activation=self.activation, input_dim=input_dim))
        # Add additional hidden layers
        for units in self.hidden_layers[1:]:
            model.add(Dense(units, activation=self.activation))
        # Add the output layer with softmax activation for multi-class classification
        model.add(Dense(self.n_classes, activation='softmax'))
        # Compile the model with Adam optimizer and categorical crossentropy loss
        model.compile(optimizer=Adam(learning_rate=self.learning_rate),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model

    def _gini(self, y):
        _, counts = np.unique(y, return_counts=True)  # Get unique values and their counts
        probabilities = counts / len(y)  # Calculate probabilities of each class
        return 1 - np.sum(probabilities ** 2)  # Calculate Gini impurity

    def _entropy(self, y):
        _, counts = np.unique(y, return_counts=True)  # Get unique values and their counts
        probabilities = counts / len(y)  # Calculate probabilities of each class
        return -np.sum(probabilities * np.log2(probabilities + 1e-10))  # Calculate entropy (add small value to avoid log(0))

    def _information_gain(self, parent, left_child, right_child):
        weight_left = len(left_child) / len(parent)  # Calculate weight of left child
        weight_right = len(right_child) / len(parent)  # Calculate weight of right child
        if self.criterion == 'gini':
            # Calculate information gain using Gini impurity
            gain = self._gini(parent) - (weight_left * self._gini(left_child) + 
                                         weight_right * self._gini(right_child))
        else:  # criterion == 'entropy'
            # Calculate information gain using entropy
            gain = self._entropy(parent) - (weight_left * self._entropy(left_child) + 
                                            weight_right * self._entropy(right_child))
        return gain

    def _best_split(self, X, y):
        m, n = X.shape  # Get number of samples and features
        if m <= self.min_samples_split:
            return None, None  # Not enough samples to split
        
        best_gain = -np.inf  # Initialize best gain to negative infinity
        best_feature, best_threshold = None, None  # Initialize best feature and threshold
        
        for feature in range(n):  # Iterate through all features
            thresholds = np.unique(X[:, feature])  # Get unique values in the feature column
            for threshold in thresholds:  # Iterate through all unique values as potential thresholds
                left_mask = X[:, feature] <= threshold  # Create mask for left split
                right_mask = ~left_mask  # Create mask for right split
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue  # Skip if either split is empty
                gain = self._information_gain(y, y[left_mask], y[right_mask])  # Calculate information gain
                if gain > best_gain:  # Update best gain, feature, and threshold if current gain is better
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold

    def _build_tree(self, X, y, depth=0):
        node = Node(depth)  # Create a new node
        node.n_samples = len(y)  # Store number of samples at this node
        
        # Build and train neural network for this node
        node.nn_model = self._build_nn(X.shape[1])
        node.nn_model.fit(X, y, epochs=self.epochs, verbose=0, batch_size=32)
        
        # Check stopping criteria
        if depth >= self.max_depth or len(np.unique(y)) == 1 or X.shape[0] <= self.min_samples_split:
            node.is_leaf = True
            return node
        
        feature, threshold = self._best_split(X, y)  # Find best split
        
        if feature is None:  # If no good split found, make this a leaf node
            node.is_leaf = True
            return node
        
        node.feature_index = feature  # Store the feature index used for splitting
        node.threshold = threshold  # Store the threshold used for splitting
        
        left_mask = X[:, feature] <= threshold  # Create mask for left split
        right_mask = ~left_mask  # Create mask for right split

        # Calculate and store information gain for this split
        node.information_gain = self._information_gain(y, y[left_mask], y[right_mask])
        
        # Recursively build left and right subtrees
        node.left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return node

    def fit(self, X, y):
        X, y = check_X_y(X, y)  # Validate input data
        self.n_classes = len(unique_labels(y))  # Get number of unique class labels
        self.n_features_ = X.shape[1]  # Store number of features
        self.classes_ = unique_labels(y)  # Store unique class labels
        
        self.root = self._build_tree(X, y)  # Build the tree
        
        self._calculate_feature_importance()  # Calculate feature importances
        
        return self

    def _calculate_feature_importance(self):
        self.tree_importance_ = np.zeros(self.n_features_)  # Initialize tree-based feature importance
        self.nn_importance_ = np.zeros(self.n_features_)  # Initialize neural network-based feature importance
        total_samples = self.root.n_samples if hasattr(self.root, 'n_samples') else 1
        
        def traverse(node):
            if node.feature_index is not None:
                # Calculate weighted information gain for tree-based importance
                n_samples = node.n_samples if hasattr(node, 'n_samples') else 1
                weighted_gain = (n_samples / total_samples) * node.information_gain
                self.tree_importance_[node.feature_index] += weighted_gain
            
            # Calculate neural network-based importance
            weights = np.abs(node.nn_model.layers[0].get_weights()[0])
            feature_importance = np.sum(weights, axis=1)
            self.nn_importance_ += feature_importance
            
            # Recursively traverse child nodes
            if node.left:
                traverse(node.left)
            if node.right:
                traverse(node.right)
        
        traverse(self.root)  # Start traversal from the root
        
        # Normalize both importance measures
        self.tree_importance_ /= np.sum(self.tree_importance_)
        self.nn_importance_ /= np.sum(self.nn_importance_)
        
        # Combine the two measures (adjust weights as needed)
        self.feature_importances_ = 0.5 * self.tree_importance_ + 0.5 * self.nn_importance_

    def predict(self, X):
        check_is_fitted(self)  # Ensure the model has been fitted
        X = check_array(X)  # Validate input data
        
        def traverse_tree(node, X):
            stack = [(node, np.arange(X.shape[0]))]  # Initialize stack with root node and all indices
            all_predictions = []
            
            while stack:
                current_node, indices = stack.pop()  # Get current node and corresponding data indices
                
                # Get predictions from the current node's neural network
                current_predictions = current_node.nn_model.predict(X[indices])
                all_predictions.append((indices, current_predictions))
                
                if not current_node.is_leaf:
                    feature_values = X[indices, current_node.feature_index]  # Get feature values for current node
                    left_mask = feature_values <= current_node.threshold  # Create mask for left split
                    right_mask = ~left_mask  # Create mask for right split
                    
                    left_indices = indices[left_mask]
                    right_indices = indices[right_mask]
                    
                    # Add child nodes to the stack if they have data
                    if right_indices.size > 0:
                        stack.append((current_node.right, right_indices))
                    if left_indices.size > 0:
                        stack.append((current_node.left, left_indices))
            
            return all_predictions
        
        predictions_list = traverse_tree(self.root, X)
        
        # Combine predictions using averaging
        final_predictions = np.zeros((X.shape[0], self.n_classes))
        prediction_counts = np.zeros(X.shape[0])
        
        for indices, predictions in predictions_list:
            final_predictions[indices] += predictions
            prediction_counts[indices] += 1
        
        # Calculate average probabilities
        final_predictions /= prediction_counts[:, np.newaxis]
        
        # Return class with highest average probability
        return np.argmax(final_predictions, axis=1)

    def predict_proba(self, X):
        check_is_fitted(self)  # Ensure the model has been fitted
        X = check_array(X)  # Validate input data
        
        def traverse_tree(node, X):
            stack = [(node, np.arange(X.shape[0]))]  # Initialize stack with root node and all indices
            all_predictions = []
            
            while stack:
                current_node, indices = stack.pop()  # Get current node and corresponding data indices
                
                # Get probability predictions from the current node's neural network
                current_predictions = current_node.nn_model.predict(X[indices])
                all_predictions.append((indices, current_predictions))
                
                if not current_node.is_leaf:
                    feature_values = X[indices, current_node.feature_index]  # Get feature values for current node
                    left_mask = feature_values <= current_node.threshold  # Create mask for left split
                    right_mask = ~left_mask  # Create mask for right split
                    
                    left_indices = indices[left_mask]
                    right_indices = indices[right_mask]
                    
                    # Add child nodes to the stack if they have data
                    if right_indices.size > 0:
                        stack.append((current_node.right, right_indices))
                    if left_indices.size > 0:
                        stack.append((current_node.left, left_indices))
            
            return all_predictions
        
        predictions_list = traverse_tree(self.root, X)
        
        # Initialize arrays to store sum of probabilities and count of predictions
        final_probabilities = np.zeros((X.shape[0], self.n_classes))
        prediction_counts = np.zeros(X.shape[0])
        
        # Combine predictions by summing probabilities
        for indices, predictions in predictions_list:
            final_probabilities[indices] += predictions
            prediction_counts[indices] += 1
        
        # Calculate average probabilities
        final_probabilities /= prediction_counts[:, np.newaxis]
        
        return final_probabilities

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))  # Calculate and return accuracy score

    def plot_feature_importance(self, feature_names=None, top_n=None):
            plt.figure(figsize=(12, 8))  # Create a new figure
            importances = self.feature_importances_  # Get feature importances
        
            indices = np.argsort(importances)[::-1]  # Sort indices by importance in descending order
            if top_n:
                indices = indices[:top_n]  # Select top N features if specified
    
            if feature_names is None:
                feature_names = [f'Feature {i}' for i in range(self.n_features_)]  # Create default feature names if not provided
    
            selected_features = [feature_names[i] for i in indices]  # Get names of selected features
            x = np.arange(len(selected_features))  # Create x-axis values
    
            # Plot bar chart of feature importances
            plt.bar(x, importances[indices], align='center', color='orange', alpha=0.7, width=0.3)
    
            plt.xlabel('Features')  # Set x-axis label
            plt.ylabel('Importance')  # Set y-axis label
            plt.title("Overall Feature Importances")  # Set plot title
            plt.xticks(x, selected_features, rotation=45, ha='right')  # Set x-axis tick labels
            plt.tight_layout()  # Adjust layout to prevent clipping of tick-labels
            plt.show()  # Display the plot

    def plot_tree_structure(tree):
        """
        Creates a clear, hierarchical visualization of the Neural Decision Tree structure
        with better spacing and organization.
        """
        import matplotlib.pyplot as plt
        import numpy as np
    
        def count_leaves(node):
            """Count the number of leaf nodes in the tree."""
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return count_leaves(node.left) + count_leaves(node.right)
    
        def get_tree_depth(node):
            """Calculate the maximum depth of the tree."""
            if node is None:
                return 0
            return 1 + max(get_tree_depth(node.left), get_tree_depth(node.right))
    
        def get_node_positions(node, depth, x_min, x_max, positions, level=0):
            """Calculate x, y positions for each node in the tree."""
            if node is None:
                return
    
            y = 1 - (level / depth)  # y-coordinate based on level
            
            if node.is_leaf:
                x = (x_min + x_max) / 2
            else:
                x = (x_min + x_max) / 2
                
                # Calculate the proportion of total leaves on each side
                left_leaves = count_leaves(node.left) if node.left else 0
                right_leaves = count_leaves(node.right) if node.right else 0
                total_leaves = left_leaves + right_leaves
                
                if total_leaves > 0:
                    left_ratio = left_leaves / total_leaves
                    split_point = x_min + (x_max - x_min) * left_ratio
                else:
                    split_point = (x_min + x_max) / 2
    
                # Recursively position children
                if node.left:
                    get_node_positions(node.left, depth, x_min, split_point, positions, level + 1)
                if node.right:
                    get_node_positions(node.right, depth, split_point, x_max, positions, level + 1)
    
            positions[node] = (x, y)
    
        def create_node_text(node, node_id):
            """Create formatted text for each node."""
            if node.is_leaf:
                return f'NN{node_id}\n(Leaf)'
            return f'NN{node_id}\nFeature {node.feature_index}\nThreshold: {node.threshold:.3f}'
    
        # Initialize the plot
        plt.figure(figsize=(20, 12))
        
        # Calculate tree dimensions
        depth = get_tree_depth(tree.root)
        
        # Dictionary to store node positions
        positions = {}
        
        # Calculate positions for all nodes
        get_node_positions(tree.root, depth, 0, 1, positions)
        
        # Dictionary to store node IDs
        node_ids = {}
        current_id = [1]  # Use list for mutable integer
    
        def draw_tree(node, positions):
            """Draw the tree with nodes and connections."""
            if node is None:
                return
    
            # Assign ID to node if not already assigned
            if node not in node_ids:
                node_ids[node] = current_id[0]
                current_id[0] += 1
    
            x, y = positions[node]
            
            # Draw connections to children
            if node.left:
                child_x, child_y = positions[node.left]
                plt.plot([x, child_x], [y, child_y], 'k-', linewidth=1, alpha=0.5)
            
            if node.right:
                child_x, child_y = positions[node.right]
                plt.plot([x, child_x], [y, child_y], 'k-', linewidth=1, alpha=0.5)
    
            # Draw node
            node_color = 'lightblue' if node.is_leaf else 'lightcoral'
            bbox_props = dict(boxstyle='round,pad=0.5', 
                             facecolor=node_color,
                             edgecolor='black',
                             alpha=0.7)
            
            plt.text(x, y, create_node_text(node, node_ids[node]),
                    ha='center', va='center',
                    bbox=bbox_props,
                    fontsize=8)
    
            # Recursively draw children
            if node.left:
                draw_tree(node.left, positions)
            if node.right:
                draw_tree(node.right, positions)
    
        # Draw the tree
        draw_tree(tree.root, positions)
    
        # Configure plot
        plt.title('Neural Decision Tree Structure', pad=20, fontsize=14)
        plt.axis('off')
        
        # Add legend
        import matplotlib.patches as patches
        legend_elements = [
            patches.Patch(facecolor='lightcoral', edgecolor='black', alpha=0.7, 
                         label='Internal Node'),
            patches.Patch(facecolor='lightblue', edgecolor='black', alpha=0.7, 
                         label='Leaf Node')
        ]
        plt.legend(handles=legend_elements, loc='upper center', 
                  bbox_to_anchor=(0.5, -0.05),
                  ncol=2, fontsize=10)
        
        # Adjust layout
        plt.tight_layout()
        plt.show()

# Example usage:
# Copy this python module to your working directory i.e. the file path where the dataset is located
# Then import the neural decision tree classifier by running the code "from NeuralDecisionTreeClassifier import NeuralDecisionTree"
# In case the python module or the class name is renamed the code to import the classifier simply becomes "from <filename> import <classname>"
# X, y = load_your_data()
# ndt = NeuralDecisionTree(max_depth=3, hidden_layers=[20, 10], epochs=50, activation='relu')
# ndt.fit(X, y)
# predictions = ndt.predict(X_test)
# ndt.plot_feature_importance(feature_names=['feature1', 'feature2', ...])
# ndt.plot_tree_structure()