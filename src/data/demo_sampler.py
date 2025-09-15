# src/data/demo_sampler.py
import random
from collections import defaultdict
from typing import List, Dict, Optional

class DemoSampler:
    def __init__(self, train_data: Optional[List[Dict]] = None):
        """Initialize the demo sampler with training data.
        
        Args:
            train_data: List of training examples with 'full_category_path' and other fields
        """
        self.train_data = train_data or []
        # Dictionary to store indices for each category at each level
        # Format: {level: {category: [indices]}}
        self.category_indices: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        self._initialize_indices()

    def _initialize_indices(self):
        """Initialize indices for each category at each level."""
        if not self.train_data:
            return

        for idx, item in enumerate(self.train_data):
            if 'full_category_path' not in item:
                continue
                
            path = item['full_category_path'].split(' > ')[1:]  # Skip 'root'
            current = "root"
            
            # Store index for each level of the path
            for level, category in enumerate(path):
                current = f"{current}/{category}"
                self.category_indices[level][current].append(idx)

    def select_demos(
        self, k: int, current_label: str, candidate_set: List[str]
    ) -> List[Dict[str, dict]]:
        """Select k demonstrations for the current category level.
        
        Args:
            k: Number of demonstrations to select
            current_label: Current category path
            candidate_set: List of possible next categories
            
        Returns:
            List of demonstrations with demo_text and demo_label
        """
        if not self.train_data or k == 0:
            return []  # zero-shot

        # Get the current level (count '/' in the path)
        level = current_label.count('/')
        
        demos = []
        # Try to get examples for each candidate category
        available_candidates = [c for c in candidate_set if self.category_indices[level][c]]
        
        if not available_candidates:
            return []

        # Calculate samples per category
        samples_per_category = max(1, k // len(available_candidates))
        
        for category in available_candidates:
            # Get indices for this category
            category_indices = self.category_indices[level][category]
            
            # Randomly sample from these indices
            selected_indices = random.sample(
                category_indices, 
                min(samples_per_category, len(category_indices))
            )
            
            # Add selected examples to demos
            for idx in selected_indices:
                example = self.train_data[idx]
                demos.append({
                    'demo_text': {
                        'question': example.get('question', ''),
                        'answer': example.get('answer', ''),
                        'aspect': example.get('aspect', ''),
                        'opinion': example.get('opinion', '')
                    },
                    'demo_label': category
                })

        # Shuffle demos
        random.shuffle(demos)
        return demos[:k]
