# PPO 技术文档

## 1. 实现目标

本目录实现离散动作空间下的 Proximal Policy Optimization（PPO），代码组织与 `REINFORCE`、`Actor-Critic` 保持一致：

- `policy.py`：Actor/Critic 网络、动作采样和旧策略概率评估。
- `agent.py`：环境交互、rollout、GAE、PPO 更新、日志、曲线和 checkpoint。

训练入口支持：

- `CartPole-v1`
- `LunarLander-v3`

实现使用单环境采样和固定长度 rollout，代码路径保持简单，便于从 Actor-Critic 过渡到 PPO。

## 2. PPO 原理

### 2.1 从 Actor-Critic 到 PPO

Actor-Critic 使用优势函数估计策略梯度：

$$
L^{PG}(\theta) = -\mathbb{E}_t
\left[\log \pi_\theta(a_t|s_t)\hat A_t\right].
$$

如果直接进行多轮梯度更新，同一批 on-policy 数据会被过度利用，策略可能在一次更新中变化太大。PPO 保存采样时的旧策略概率，并定义概率比：

$$
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}
{\pi_{\theta_{old}}(a_t|s_t)}
= \exp\left(\log\pi_\theta-log\pi_{\theta_{old}}\right).
$$

### 2.2 Clipped surrogate objective

PPO 将概率比限制在 $[1-\epsilon,1+\epsilon]$：

$$
L^{CLIP}(\theta) = -\mathbb{E}_t
\left[\min\left(r_t\hat A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right].
$$

当新策略试图让一个动作的概率变化过大时，clipping 会限制该样本继续产生更大的收益，避免策略更新失控。本实现默认 `clip_epsilon=0.2`。

训练时还加入熵正则：

$$
L_{actor}=L^{CLIP}-\beta\mathbb{E}_t[\mathcal{H}(\pi_\theta(\cdot|s_t))].
$$

熵项鼓励训练早期保留探索，`--entropy-coef` 可以调整它。

### 2.3 GAE 与 Critic

TD residual 为：

$$
\delta_t=r_t+\gamma V(s_{t+1})\cdot m_t-V(s_t),
$$

GAE 反向累积：

$$
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}.
$$

其中 $m_t$ 控制是否可以 bootstrap，$c_t$ 控制 GAE 是否跨 transition 继续累积：

- `terminated`：真正终止，$m_t=0,c_t=0$。
- `truncated`：时间上限截断，$m_t=1,c_t=0$，使用最终状态价值 bootstrap，但不连接到重置后的新 episode。
- rollout 中普通 transition：$m_t=1,c_t=1$。

Critic 拟合 `returns = advantages + old_values`。由于 return 没有归一化，默认关闭 value clipping；
传入正数 `--value-clip-range` 才会启用绝对值范围的 clipping。本实现直接使用环境原始 reward。

## 3. 代码说明

### 3.1 `policy.py`

`ActorCriticNet` 包含两个独立的 MLP：

1. `actor` 输出每个离散动作的 logits，并通过 `Categorical` 构造策略分布。
2. `critic` 输出状态价值 $V(s)$。

`sample_action()` 用于环境交互，返回 action、log probability、entropy 和 value。
`evaluate_actions()` 在 PPO 更新时重新计算新策略下的 log probability 和 entropy。

### 3.2 `agent.py` 的一次更新

一次 PPO update 的流程是：

1. 采样固定长度的 on-policy rollout。
2. 保存 normalized observation、action、旧 log probability、旧 value、reward 和终止 mask。
3. 使用 GAE 计算 advantage 与 value target。
4. 在整个 rollout 上标准化 advantage。
5. 随机打乱样本，进行多轮 minibatch PPO 更新。
6. 计算 ratio、clipped actor objective 和 value loss。
7. 使用一个带有 Actor/Critic 两个 learning-rate 参数组的 Adam，同时更新两个网络，并进行梯度裁剪。
8. 按总环境步数线性衰减 learning rate，最低保持初始值的 `10%`。
9. 逐 episode 记录最近 100 轮平均 reward；只有完整 100 轮窗口刷新历史最佳时，才保存 best checkpoint。

默认衰减周期为 `1,000,000` 步；传入 `--lr-decay-steps 0` 可以关闭衰减。

### 3.3 Observation normalization

`RunningMeanStd` 在线维护 observation 的 mean、variance 和 count，训练时使用：

$$
\tilde s_t = \frac{s_t-\mu}{\sqrt{\sigma^2+\epsilon}}.
$$

统计量和模型一起写入 checkpoint。评估时只读取统计量，不再更新它，保证训练和测试使用相同的输入尺度。通过 `--no-obs-normalization` 可以进行原始 observation 对照实验。

## 4. 运行命令

在仓库根目录执行：

### CartPole

```powershell
& ".\Policy-RL\Scripts\python.exe" ".\PPO\agent.py" `
    --env-id CartPole-v1 `
    --train `
    --episodes 2000 `
    --target-reward 475 `
    --eval-episodes 20 `
    --seed 42
```

### LunarLander

```powershell
& ".\Policy-RL\Scripts\python.exe" ".\PPO\agent.py" `
    --env-id LunarLander-v3 `
    --train `
    --episodes 20000 `
    --target-reward 270 `
    --rollout-steps 2048 `
    --update-epochs 10 `
    --minibatch-size 64 `
    --value-clip-range 0 `
    --lr-decay-steps 1000000 `
    --min-lr-ratio 0.1 `
    --eval-episodes 20 `
    --seed 42
```

训练结束后，不加 `--train` 会自动加载当前环境目录下的 `best_policy.pth`。例如渲染 LunarLander：

```powershell
& ".\Policy-RL\Scripts\python.exe" ".\PPO\agent.py" `
    --env-id LunarLander-v3 `
    --checkpoint ".\PPO\checkpoints\LunarLander-v3\best_policy.pth" `
    --eval-episodes 5 `
    --render `
    --seed 42
```

模型、曲线和日志按环境隔离保存：

```text
PPO/
├── agent.py
├── policy.py
├── TECHNICAL.md
├── checkpoints/
│   ├── CartPole-v1/
│   └── LunarLander-v3/
├── plots/
│   ├── CartPole-v1/
│   └── LunarLander-v3/
└── PPO_<env_id>.log
```

## 5. 验证标准

训练验收使用训练过程中逐 episode 计算的 `episode_rewards[-100:]` 均值：

- `CartPole-v1`：最近 100 轮平均 reward `>=475`。
- `LunarLander-v3`：最近 100 轮平均 reward `>=270`。

评估阶段使用贪心动作 `argmax(logits)`，只作为 checkpoint 泛化能力的补充参考，不替代训练过程中的最近100轮指标。
