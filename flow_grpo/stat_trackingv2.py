import numpy as np
from collections import deque
import torch

class PerPromptStatTracker:
    def __init__(self, global_std=False):
        self.global_std = global_std
        self.stats = {}
        self.history_prompts = set()

    def update(self, prompts, rewards, type='grpo'):
        prompts = np.array(prompts)
        rewards = np.array(rewards, dtype=np.float64)

        # ✅ 构造全 0 的 advantage，保持原始长度
        advantages = np.zeros_like(rewards)

        # ✅ 找出有效（第一个 reward ≠ -1）的样本
        valid_mask = rewards[:, 0] != -1
        num_invalid = np.sum(~valid_mask)
        invalid_ratio = num_invalid / len(prompts)

        valid_prompts = prompts[valid_mask]
        valid_rewards = rewards[valid_mask]

        # ✅ 第一次循环：更新历史 stats
        unique = np.unique(valid_prompts)
        for prompt in unique:
            prompt_rewards = valid_rewards[valid_prompts == prompt]
            if prompt not in self.stats:
                self.stats[prompt] = []
            self.stats[prompt].extend(prompt_rewards)
            self.history_prompts.add(hash(prompt))

        # ✅ 第二次循环：计算每个 prompt 的 advantage，只更新有效位置
        for prompt in unique:
            self.stats[prompt] = np.stack(self.stats[prompt])
            prompt_rewards = valid_rewards[valid_prompts == prompt]
            this_mask = (prompts == prompt) & valid_mask  # 映射回原始位置

            mean = np.mean(self.stats[prompt], axis=0, keepdims=True)
            std = (
                np.std(valid_rewards, axis=0, keepdims=True) + 1e-4
                if self.global_std else
                np.std(self.stats[prompt], axis=0, keepdims=True) + 1e-4
            )

            if type == 'grpo':
                advantages[this_mask] = (prompt_rewards - mean) / std
            elif type == 'rwr':
                advantages[this_mask] = prompt_rewards
            elif type == 'sft':
                is_best = (torch.tensor(prompt_rewards) == torch.max(torch.tensor(prompt_rewards))).float().numpy()
                advantages[this_mask] = is_best
            elif type == 'dpo':
                prompt_advantages = torch.tensor(prompt_rewards)
                max_idx = torch.argmax(prompt_advantages)
                min_idx = torch.argmin(prompt_advantages)
                if max_idx == min_idx:
                    min_idx = 0
                    max_idx = 1
                result = torch.zeros_like(prompt_advantages).float()
                result[max_idx] = 1.0
                result[min_idx] = -1.0
                advantages[this_mask] = result.numpy()
            elif type=='compare':
                #advantages[prompts == prompt] = (prompt_rewards > np.percentile(prompt_rewards, 90)).astype(np.float32)
                print('len(prompt_rewards)', len(prompt_rewards))
                k = max(1, int(0.2 * len(prompt_rewards)))
                print('k: ', k)
                topk_idx = np.argsort(-prompt_rewards[:, 0])[:k]
                print('topk_idx: \n', topk_idx)
                mask = np.zeros_like(prompt_rewards, dtype=np.float32)
                mask[topk_idx] = 1
                advantages[prompts == prompt] = mask
                print('prompts == prompt: ', prompts == prompt)
        return advantages, invalid_ratio

    def get_stats(self):
        avg_group_size = sum(len(v) for v in self.stats.values()) / len(self.stats) if self.stats else 0
        history_prompts = len(self.history_prompts)
        return avg_group_size, history_prompts
    
    def clear(self):
        self.stats = {}

def main():
    tracker = PerPromptStatTracker()
    prompts = ['a', 'b', 'a', 'c', 'b', 'a']
    rewards = [1, 2, 3, 4, 5, 6]
    advantages = tracker.update(prompts, rewards)
    print("Advantages:", advantages)
    avg_group_size, history_prompts = tracker.get_stats()
    print("Average Group Size:", avg_group_size)
    print("History Prompts:", history_prompts)
    tracker.clear()
    print("Stats after clear:", tracker.stats)

if __name__ == "__main__":
    main()