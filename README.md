# PPO

A Proximal Policy Optimization (PPO) reinforcement learning addon for the Bereshit physics and simulation engine.

## Installation

### 1. Install Bereshit

Follow the installation instructions in the [Bereshit repository](https://github.com/yalyzak/bereshit) before continuing.
## Directory structure

After installation, your project should have the following structure:

```text
bereshit/
├── requirements.txt
├── bereshitCore/
│   └── requirements.txt
└── addons/
```

### 2. Clone the PPO repository

From the root of the cloned Bereshit repository, navigate to the addons directory:

``` bash
cd bereshit/addons
```

Clone the PPO repository:

``` bash
git clone https://github.com/yalyzak/PPO.git
cd PPO
```

### 3. Install dependencies

Make sure you are using the same Python environment as Bereshit, then run:

``` bash
python -m pip install -r requirements.txt
```

PPO is now installed as a Bereshit addon.


## Related repositories

- [Bereshit](https://github.com/yalyzak/bereshit)
- [BereshitCore](https://github.com/yalyzak/bereshitCore)
