# 用户指南

## 目录
1. [快速开始](#快速开始)
2. [数据准备](#数据准备)
3. [特征工程](#特征工程)
4. [模型训练](#模型训练)
5. [结果评估](#结果评估)
6. [常见问题](#常见问题)

## 快速开始

### 环境配置

1. **克隆项目**
```bash
git clone https://github.com/username/electricity-price-prediction.git
cd electricity-price-prediction
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **启动Jupyter Notebook**
```bash
jupyter notebook EDA.ipynb
```

### 5分钟快速体验

```python
# 导入必要库
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# 1. 加载数据
data = pd.read_csv('data/electricity_price_parsed.csv')
print(f"数据形状: {data.shape}")

# 2. 基础特征工程
def quick_feature_engineering(df):
    """快速特征工程"""
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 时间特征
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    
    # 滞后特征
    df['price_lag1'] = df['price'].shift(1)
    df['price_lag24'] = df['price'].shift(24)
    
    return df.dropna()

features = quick_feature_engineering(data)

# 3. 快速建模
import lightgbm as lgb
from sklearn.metrics import mean_squared_error

# 准备数据
feature_cols = ['hour', 'day_of_week', 'month', 'price_lag1', 'price_lag24']
X = features[feature_cols]
y = features['price']

# 分割数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练模型
model = lgb.LGBMRegressor(random_state=42, verbosity=-1)
model.fit(X_train, y_train)

# 预测和评估
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse:.4f}")
```

## 数据准备

### 数据格式要求

电力价格数据应包含以下字段：

| 字段名 | 类型 | 描述 | 示例 |
|--------|------|------|------|
| timestamp | datetime | 时间戳 | 2023-01-01 00:00:00 |
| price | float | 电力价格 | 45.67 |
| demand | float | 电力需求 | 1234.5 |
| supply | float | 电力供应 | 1345.2 |
| temperature | float | 温度 | 25.3 |
| humidity | float | 湿度 | 65.2 |

### 数据质量检查

```python
def data_quality_check(df):
    """数据质量检查"""
    print("=== 数据质量报告 ===")
    print(f"数据形状: {df.shape}")
    print(f"时间范围: {df['timestamp'].min()} 到 {df['timestamp'].max()}")
    
    # 缺失值检查
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"\n缺失值情况:")
        print(missing[missing > 0])
    else:
        print("\n✓ 无缺失值")
    
    # 异常值检查
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
        if len(outliers) > 0:
            print(f"{col}: {len(outliers)}个异常值")
    
    return df

# 使用示例
data_clean = data_quality_check(data)
```

## 特征工程

### 时间特征

```python
def create_time_features(df, timestamp_col='timestamp'):
    """创建时间特征"""
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    
    # 基础时间特征
    df['year'] = df[timestamp_col].dt.year
    df['month'] = df[timestamp_col].dt.month
    df['day'] = df[timestamp_col].dt.day
    df['hour'] = df[timestamp_col].dt.hour
    df['day_of_week'] = df[timestamp_col].dt.dayofweek
    df['day_of_year'] = df[timestamp_col].dt.dayofyear
    df['week_of_year'] = df[timestamp_col].dt.isocalendar().week
    
    # 周期性特征（sin/cos编码）
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # 季节特征
    df['season'] = df['month'].map({
        12: 'winter', 1: 'winter', 2: 'winter',
        3: 'spring', 4: 'spring', 5: 'spring',
        6: 'summer', 7: 'summer', 8: 'summer',
        9: 'autumn', 10: 'autumn', 11: 'autumn'
    })
    
    # 是否工作日
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    return df
```

### 滞后特征

```python
def create_lag_features(df, target_col='price', lags=[1, 2, 3, 6, 12, 24, 48, 168]):
    """创建滞后特征"""
    df = df.copy()
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    return df

def create_rolling_features(df, target_col='price', windows=[3, 6, 12, 24, 72, 168]):
    """创建滚动统计特征"""
    df = df.copy()
    
    for window in windows:
        df[f'{target_col}_roll_mean_{window}'] = df[target_col].rolling(window).mean()
        df[f'{target_col}_roll_std_{window}'] = df[target_col].rolling(window).std()
        df[f'{target_col}_roll_min_{window}'] = df[target_col].rolling(window).min()
        df[f'{target_col}_roll_max_{window}'] = df[target_col].rolling(window).max()
    
    return df
```

### 交叉特征

```python
def create_interaction_features(df, numerical_cols=None, categorical_cols=None):
    """创建交叉特征"""
    df = df.copy()
    
    if numerical_cols is None:
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 数值特征之间的交叉
    for i, col1 in enumerate(numerical_cols):
        for j, col2 in enumerate(numerical_cols[i+1:], i+1):
            # 乘积特征
            df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
            # 比值特征
            df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-8)
    
    # 类别特征与数值特征交叉
    if categorical_cols:
        for cat_col in categorical_cols:
            for num_col in numerical_cols:
                df[f'{cat_col}_{num_col}_mean'] = df.groupby(cat_col)[num_col].transform('mean')
                df[f'{cat_col}_{num_col}_std'] = df.groupby(cat_col)[num_col].transform('std')
    
    return df
```

### 目标编码

```python
def target_encode_kfold(df, categorical_cols, target_col, n_splits=5):
    """K折目标编码"""
    from sklearn.model_selection import KFold
    
    df = df.copy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    for col in categorical_cols:
        df[f'{col}_target_encoded'] = 0
        
        for train_idx, val_idx in kf.split(df):
            # 计算训练集中每个类别的目标均值
            target_means = df.iloc[train_idx].groupby(col)[target_col].mean()
            
            # 应用到验证集
            df.loc[val_idx, f'{col}_target_encoded'] = df.loc[val_idx, col].map(target_means)
    
    return df
```

## 模型训练

### 单模型训练

```python
def train_lightgbm(X_train, y_train, X_val, y_val, params=None):
    """训练LightGBM模型"""
    import lightgbm as lgb
    
    if params is None:
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 64,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.9,
            'bagging_freq': 1,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'random_state': 42,
            'verbosity': -1
        }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=100),
            lgb.log_evaluation(0)
        ]
    )
    
    return model
```

### 超参数优化

```python
def optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=100):
    """使用Optuna优化LightGBM超参数"""
    import optuna
    import lightgbm as lgb
    from sklearn.metrics import mean_squared_error
    
    def objective(trial):
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': trial.suggest_int('num_leaves', 10, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
            'random_state': 42,
            'verbosity': -1
        }
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(0)
            ]
        )
        
        y_pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        
        return rmse
    
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials)
    
    print(f"最佳RMSE: {study.best_value:.6f}")
    print(f"最佳参数: {study.best_params}")
    
    return study.best_params
```

### 集成模型训练

```python
class EnsembleModel:
    def __init__(self):
        self.models = {}
        self.meta_model = None
        self.preprocessing = {}
    
    def train_base_models(self, X_train, y_train, X_val, y_val):
        """训练基础模型"""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        import lightgbm as lgb
        import xgboost as xgb
        import catboost as cb
        
        predictions = {}
        
        # LightGBM
        lgb_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'verbosity': -1,
            'random_state': 42
        }
        train_data = lgb.Dataset(X_train, label=y_train)
        lgb_model = lgb.train(lgb_params, train_data, num_boost_round=500)
        self.models['lgb'] = lgb_model
        predictions['lgb'] = lgb_model.predict(X_val)
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(random_state=42, verbosity=0)
        xgb_model.fit(X_train, y_train)
        self.models['xgb'] = xgb_model
        predictions['xgb'] = xgb_model.predict(X_val)
        
        # CatBoost
        cb_model = cb.CatBoostRegressor(verbose=False, random_state=42)
        cb_model.fit(X_train, y_train)
        self.models['catboost'] = cb_model
        predictions['catboost'] = cb_model.predict(X_val)
        
        # Ridge (需要预处理)
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        X_train_processed = scaler.fit_transform(imputer.fit_transform(X_train))
        X_val_processed = scaler.transform(imputer.transform(X_val))
        
        ridge_model = Ridge(random_state=42)
        ridge_model.fit(X_train_processed, y_train)
        self.models['ridge'] = ridge_model
        self.preprocessing['imputer'] = imputer
        self.preprocessing['scaler'] = scaler
        predictions['ridge'] = ridge_model.predict(X_val_processed)
        
        # Random Forest
        rf_model = RandomForestRegressor(random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        self.models['rf'] = rf_model
        predictions['rf'] = rf_model.predict(X_val)
        
        return predictions
    
    def train_meta_model(self, meta_X, meta_y):
        """训练元模型"""
        from sklearn.linear_model import Ridge
        
        self.meta_model = Ridge(random_state=42)
        self.meta_model.fit(meta_X, meta_y)
        
        return self.meta_model
    
    def predict(self, X_test):
        """集成预测"""
        # 生成基础预测
        base_predictions = {}
        
        base_predictions['lgb'] = self.models['lgb'].predict(X_test)
        base_predictions['xgb'] = self.models['xgb'].predict(X_test)
        base_predictions['catboost'] = self.models['catboost'].predict(X_test)
        
        # Ridge预测（需要预处理）
        X_test_processed = self.preprocessing['scaler'].transform(
            self.preprocessing['imputer'].transform(X_test)
        )
        base_predictions['ridge'] = self.models['ridge'].predict(X_test_processed)
        
        base_predictions['rf'] = self.models['rf'].predict(X_test)
        
        # 元模型预测
        meta_X = pd.DataFrame(base_predictions)
        final_prediction = self.meta_model.predict(meta_X)
        
        return final_prediction, base_predictions
```

## 结果评估

### 评估指标

```python
def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R²': r2
    }

def print_metrics(y_true, y_pred, model_name="Model"):
    """打印评估指标"""
    metrics = calculate_metrics(y_true, y_pred)
    
    print(f"=== {model_name} 性能指标 ===")
    print(f"RMSE:  {metrics['RMSE']:.6f}")
    print(f"MAE:   {metrics['MAE']:.6f}")
    print(f"MAPE:  {metrics['MAPE']:.3f}%")
    print(f"R²:    {metrics['R²']:.6f}")
    print("-" * 30)
```

### 可视化分析

```python
def plot_prediction_analysis(y_true, y_pred, model_name="Model"):
    """预测结果分析图"""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 真实值vs预测值散点图
    axes[0, 0].scatter(y_true, y_pred, alpha=0.6)
    axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('真实值')
    axes[0, 0].set_ylabel('预测值')
    axes[0, 0].set_title(f'{model_name} - 真实值vs预测值')
    
    # 2. 残差图
    residuals = y_true - y_pred
    axes[0, 1].scatter(y_pred, residuals, alpha=0.6)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('预测值')
    axes[0, 1].set_ylabel('残差')
    axes[0, 1].set_title(f'{model_name} - 残差分析')
    
    # 3. 残差分布
    axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('残差')
    axes[1, 0].set_ylabel('频数')
    axes[1, 0].set_title(f'{model_name} - 残差分布')
    
    # 4. 时间序列对比
    indices = range(len(y_true))
    axes[1, 1].plot(indices, y_true, label='真实值', alpha=0.8)
    axes[1, 1].plot(indices, y_pred, label='预测值', alpha=0.8)
    axes[1, 1].set_xlabel('时间点')
    axes[1, 1].set_ylabel('价格')
    axes[1, 1].set_title(f'{model_name} - 时间序列对比')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # 计算并显示指标
    print_metrics(y_true, y_pred, model_name)
```

## 常见问题

### Q1: 模型训练很慢怎么办？

**A:** 可以尝试以下方法：
- 减少特征数量，进行特征选择
- 调整模型参数，如减少`num_boost_round`
- 使用更少的超参数优化试验次数
- 使用更小的数据集进行初步测试

### Q2: 预测精度不够高？

**A:** 建议从以下方面改进：
- 增加更多相关特征
- 尝试不同的特征工程方法
- 调整模型超参数
- 使用集成学习方法
- 检查数据质量，处理异常值

### Q3: 内存不足错误？

**A:** 解决方案：
- 分批处理数据
- 减少特征维度
- 使用更高效的数据类型
- 清理不必要的变量

### Q4: 如何处理缺失值？

**A:** 推荐方法：
- 数值特征：使用中位数填充
- 类别特征：使用众数或创建"未知"类别
- 时间序列：使用前向填充或插值

### Q5: 模型预测出现异常值？

**A:** 检查步骤：
- 验证输入数据格式
- 检查特征工程过程
- 确认模型训练是否正常
- 使用预测值后处理，限制合理范围

### Q6: 如何提高模型泛化能力？

**A:** 改进建议：
- 使用时间序列交叉验证
- 增加正则化参数
- 使用更多样化的训练数据
- 采用集成学习方法
- 进行模型融合

---

**📞 需要更多帮助？**

如果遇到其他问题，请查看：
- [API参考文档](api_reference.md)
- [实验结果文档](experiments.md)
- 或提交Issue到项目仓库