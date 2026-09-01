# Actor-Critic 技术文档

## 1. 实现目标

本目录实现离散动作空间下的经典 Episodic Actor-Critic，并使用 Gymnasium 的以下环境验证：

- `CartPole-v1`
- `LunarLander-v3`

代码组织与 `REINFORCE` 保持一致：`agent.py` 负责环境交互、训练循环、日志和模型保存，`policy.py` 负责 Actor/Critic 网络及动作采样。

## 2. 算法原理

### 2.1 Policy Gradient

策略网络表示为 `π_θ(a|s)`，目标是最大化期望折扣回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[G_0],
\qquad
G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}.
$$
REINFORCE 使用 `G_t` 直接乘在 `log π_θ(a_t|s_t)` 上，梯度方差较大。Actor-Critic 引入状态价值函数：

$$
V_\phi(s_t) \approx \mathbb{E}[G_t|s_t].
$$


### 2.2 Advantage 与两个优化目标

Critic 用来估计 baseline，Actor 使用优势函数：

$$
A_t = G_t - V_\phi(s_t).
$$
因此 Actor 的损失为：

$$
L_{actor} = -\frac{1}{T}\sum_t \log \pi_\theta(a_t|s_t)\,\hat A_t
             - \beta \frac{1}{T}\sum_t \mathcal{H}(\pi_\theta(\cdot|s_t)),
$$
其中 `β` 是熵正则系数。熵项鼓励早期探索，避免策略过早退化为确定性策略。

Critic 拟合回报目标：

$$
L_{critic} = c_v \cdot \operatorname{SmoothL1}(V_\phi(s_t), G_t).
$$
本实现使用 GAE（`lambda=0.95`）估计优势：先计算带 bootstrap 的 TD residual，再沿轨迹反向累积。它仍然是 Actor-Critic 的优势估计，只是比单纯的 Monte-Carlo return 更稳定。若 episode 因时间上限截断而结束，则用终止状态的 `V(s_T)` 对回报进行 bootstrap；如果环境真正终止，则 bootstrap 值为 0。训练时还维护在线 observation mean/std，并在 checkpoint 中一并保存。

## 3. 代码说明

### `policy.py`

`ActorCriticNet` 内部包含两个独立 MLP：

1. `actor` 输出离散动作 logits，通过 `Categorical(logits=...)` 构造策略分布。
2. `critic` 输出一个标量状态价值。

`sample_action()` 返回动作、动作的 `log_prob`、策略熵和当前状态价值。训练时保存前三类张量，回合结束后统一计算 loss。`get_action()` 使用最大 logits 对应的动作进行贪心评估。

### `agent.py`

训练循环的核心顺序如下：

1. 从环境采样一条完整轨迹，并在线更新 observation normalization 统计量。
2. 计算 TD residual，再用 GAE 反向计算 advantage 和 value target。
3. 对 advantage 做标准化，降低单回合梯度尺度波动。
5. 更新 Actor：策略梯度损失 + 熵正则。
6. 更新 Critic：Smooth L1 value loss。
7. 对 Actor/Critic 分别做梯度裁剪，记录最近 100 轮平均奖励。

Actor 与 Critic 使用独立优化器，避免对同一计算图重复反向传播，也允许给两者设置不同学习率。默认 LunarLander 使用 Actor 学习率 `3e-4`、Critic 学习率 `1e-3`；CartPole 使用更快的 Actor 学习率 `1e-3`。

## 4. 运行方式

在仓库根目录执行：

```powershell
& ".\Policy-RL\Scripts\python.exe" ".\Actor-Critic\agent.py" `
    --env-id CartPole-v1 `
    --train `
    --episodes 2000 `
    --target-reward 475
```

训练 LunarLander：

```powershell
& ".\Policy-RL\Scripts\python.exe" ".\Actor-Critic\agent.py" `
    --env-id LunarLander-v3 `
    --train `
    --episodes 10000 `
    --target-reward 250
```

训练结束后，模型会按环境分别保存到 `Actor-Critic/checkpoints/{env_id}/`，曲线保存到 `Actor-Critic/plots/{env_id}/training_curve.png`，日志保存到 `Actor-Critic/ACTOR_CRITIC_{env_id}.log`。这样 CartPole 和 LunarLander 的产物不会互相覆盖。不加 `--train` 且不指定 `--checkpoint` 时，程序会自动加载当前环境目录下的 `best_policy.pth` 并进行贪心评估。

## 5. 与 REINFORCE 的关系

两种方法都使用同一个策略梯度目标，但方差处理方式不同：

| 方法 | Actor 权重 | Baseline | 额外网络 | 典型特点 |
| --- | --- | --- | --- | --- |
| REINFORCE | `G_t` | 无 | 无 | 无偏但方差大，通常需要更多 episode |
| Actor-Critic | `G_t - V(s_t)` | 学习得到的 Critic | Value network | 方差更低，通常收敛更快 |

这里的 Actor-Critic 没有引入 PPO 的 clipping、GAE 或 replay buffer，保留了经典策略梯度方法的核心结构，便于和仓库中的 REINFORCE 做直接对比。

## 6. 验证指标

主要指标是训练过程中 `episode_rewards[-100:]` 的均值，即最近 100 轮平均 reward。LunarLander 的 solved 标准通常取最近 100 轮平均 reward 不低于 200；本项目还要求超过现有 REINFORCE 的约 190 基线，因此训练报告应至少记录：环境、seed、训练 episode 数、最佳最近 100 轮均值和最终评估回报。

本次实际验证使用 `seed=42` 训练、`seed=123` 评估，环境为 `gymnasium 1.3.0`：

| 环境 | 训练轮数 | 最佳 checkpoint 轮次 | 最佳最近 100 轮均值 | 独立贪心评估 |
| --- | ---: | ---: | ---: | ---: |
| `CartPole-v1` | 535 | 535 | 478.15 | 20/20 为 500.0，均值 500.0 |
| `LunarLander-v3` | 10000 | 9764 | 244.49 | 20 轮均值 251.22 |

因此，LunarLander 的 Actor-Critic 最佳最近 100 轮均值 `244.49`，高于仓库中 REINFORCE 的约 `190` 基线；独立、带固定评估 seed 的 20 轮贪心评估均值为 `251.22`。LunarLander 训练直到预设的 10000 轮结束，虽然没有触发 `250` 的早停阈值，但已经满足本项目要求的超过 `190` 的验证目标。
