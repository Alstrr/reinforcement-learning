# Эксперименты по обучению с подкреплением

Три эксперимента на средах Gymnasium: FrozenLake, CliffWalking и CartPole. В репозитории есть код, графики и сводки фактических прогонов.

| Среда | Что сравнивается | Результат |
|---|---|---|
| FrozenLake | Q-learning при разных скоростях обучения и стратегиях исследования | Базовая политика достигла цели в 69,2% эпизодов оценки. При меньшем шаге обучения доля выросла до 71,8%, но обучение заняло больше эпизодов. |
| CliffWalking | SARSA и Q-learning | При исследовании SARSA реже падала с обрыва: 4,35% против 31,5% у Q-learning. При жадном выборе Q-learning проходил в среднем 13 шагов против 15,2 у SARSA. |
| CartPole | DQN и варианты без отдельных компонентов, Double DQN и Dueling DQN | У DQN с replay buffer и целевой сетью медиана финальной оценки составила 500 против 127,35 у наивного варианта. По ходу обучения наблюдались провалы даже у полной модели. |

Результаты относятся к указанным средам и настройкам. Метрики разных сред между собой не сравниваются.

![Кривые обучения SARSA и Q-learning](learning.png)

![Сравнение конфигураций DQN](ablation.png)

## Запуск

Python 3.12. Для FrozenLake и CliffWalking достаточно первых трёх библиотек. Для CartPole нужен PyTorch.

```sh
python -m pip install gymnasium numpy matplotlib
python lab7_q_learning_frozenlake.py
python lab8_sarsa_cliffwalking.py

python -m pip install torch
python lab11_dqn.py --only dqn --seed 20261123 --workers 1
```

Для полной серии CartPole запусти скрипт без параметров `--only` и `--seed`. Она включает 25 конфигураций по пять запусков и выполняется на CPU. Версии библиотек и оборудование могут влиять на воспроизводимость чисел.

Таблицы: [FrozenLake](frozenlake-results.csv), [CliffWalking](cliffwalking-results.csv), [CartPole](cartpole-results.csv).

