# API 参考文档

本文档详细描述了电力价格预测系统的所有API接口、函数和类的使用方法。

## 目录
1. [数据处理模块](#数据处理模块)
2. [特征工程模块](#特征工程模块)
3. [模型训练模块](#模型训练模块)
4. [评估指标模块](#评估指标模块)
5. [可视化模块](#可视化模块)

## 数据处理模块

### `load_electricity_data()`

加载电力价格数据并进行基础清洗。

**参数:**
- `file_path` (str): 数据文件路径
- `parse_dates` (bool, 可选): 是否解析时间列，默认True
- `encoding` (str, 可选): 文件编码，默认'utf-8'

**返回:**
- `pandas.DataFrame`: 清洗后的数据框

**示例:**
```python
data = load_electricity_data('data/electricity_price.csv')
print(data.shape)
```

### `data_quality_check()`

检查数据质量，包括缺失值、异常值、数据类型等。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `price_col` (str, 可选): 价格列名，默认'price'
- `timestamp_col` (str, 可选): 时间戳列名，默认'timestamp'

**返回:**
- `dict`: 数据质量报告字典

**示例:**
```python
quality_report = data_quality_check(data)
print(quality_report['missing_values'])
```

### `handle_missing_values()`

处理数据中的缺失值。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `method` (str, 可选): 处理方法 ['drop', 'forward_fill', 'interpolate']，默认'interpolate'
- `columns` (list, 可选): 需要处理的列名列表，默认None（处理所有列）

**返回:**
- `pandas.DataFrame`: 处理后的数据框

## 特征工程模块

### `create_time_features()`

创建时间相关特征。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `timestamp_col` (str, 可选): 时间戳列名，默认'timestamp'
- `include_cyclical` (bool, 可选): 是否包含周期性编码，默认True

**返回:**
- `pandas.DataFrame`: 添加时间特征后的数据框

**生成的特征:**
- `year`, `month`, `day`, `hour`, `day_of_week`, `day_of_year`
- `hour_sin`, `hour_cos` (周期性编码)
- `dow_sin`, `dow_cos` (星期周期性编码)
- `season` (季节分类)
- `is_weekend` (是否周末)

**示例:**
```python
df_with_time = create_time_features(data)
```

### `create_lag_features()`

创建滞后特征。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `target_col` (str): 目标列名
- `lags` (list): 滞后期列表，默认[1, 2, 3, 6, 12, 24, 48, 168]
- `rolling_windows` (list, 可选): 滚动窗口大小列表

**返回:**
- `pandas.DataFrame`: 添加滞后特征后的数据框

**示例:**
```python
df_with_lags = create_lag_features(data, 'price', lags=[1, 24, 168])
```

### `create_rolling_features()`

创建滚动统计特征。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `target_col` (str): 目标列名
- `windows` (list): 窗口大小列表，默认[3, 6, 12, 24, 72, 168]
- `stats` (list): 统计量列表，默认['mean', 'std', 'min', 'max']

**返回:**
- `pandas.DataFrame`: 添加滚动特征后的数据框

### `create_interaction_features()`

创建特征交叉。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `numerical_cols` (list, 可选): 数值型特征列表
- `categorical_cols` (list, 可选): 分类特征列表
- `max_interactions` (int, 可选): 最大交叉特征数，默认20

**返回:**
- `pandas.DataFrame`: 添加交叉特征后的数据框

### `target_encode_kfold()`

K折目标编码。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `categorical_cols` (list): 分类特征列名列表
- `target_col` (str): 目标列名
- `n_splits` (int, 可选): 折数，默认5
- `smoothing` (float, 可选): 平滑参数，默认1.0

**返回:**
- `pandas.DataFrame`: 目标编码后的数据框

### `create_fourier_features()`

创建傅里叶变换特征，捕获周期性模式。

**参数:**
- `df` (pandas.DataFrame): 输入数据框
- `timestamp_col` (str): 时间戳列名
- `periods` (list): 周期列表（小时为单位），默认[24, 168, 8760]
- `n_terms` (int, 可选): 傅里叶项数，默认3

**返回:**
- `pandas.DataFrame`: 添加傅里叶特征后的数据框

## 模型训练模块

### `LightGBMTrainer` 类

LightGBM模型训练器。

#### 初始化参数:
- `params` (dict, 可选): LightGBM参数字典
- `categorical_features` (list, 可选): 分类特征列表

#### 方法:

##### `train()`

训练模型。

**参数:**
- `X_train` (pandas.DataFrame): 训练特征
- `y_train` (pandas.Series): 训练目标
- `X_val` (pandas.DataFrame, 可选): 验证特征
- `y_val` (pandas.Series, 可选): 验证目标
- `num_boost_round` (int, 可选): 提升轮数，默认1000

**返回:**
- `lightgbm.Booster`: 训练好的模型

##### `predict()`

进行预测。

**参数:**
- `X` (pandas.DataFrame): 预测特征
- `num_iteration` (int, 可选): 使用的迭代次数

**返回:**
- `numpy.ndarray`: 预测结果

### `HyperparameterOptimizer` 类

超参数优化器。

#### 初始化参数:
- `model_type` (str): 模型类型 ['lightgbm', 'xgboost', 'catboost']
- `n_trials` (int, 可选): 优化试验次数，默认100

#### 方法:

##### `optimize()`

执行超参数优化。

**参数:**
- `X_train`, `y_train`, `X_val`, `y_val`: 训练和验证数据
- `direction` (str, 可选): 优化方向 ['minimize', 'maximize']，默认'minimize'

**返回:**
- `dict`: 最优参数字典

### `EnsembleTrainer` 类

集成模型训练器。

#### 初始化参数:
- `base_models` (dict): 基础模型配置字典
- `meta_model` (object, 可选): 元模型对象
- `cv_strategy` (str, 可选): 交叉验证策略，默认'TimeSeriesSplit'

#### 方法:

##### `train_stacking()`

训练Stacking集成模型。

**参数:**
- `X_train`, `y_train`: 训练数据
- `cv_splits` (int, 可选): 交叉验证折数，默认5

**返回:**
- `dict`: 包含基础模型和元模型的字典

##### `train_blending()`

训练Blending集成模型。

**参数:**
- `X_train`, `y_train`, `X_val`, `y_val`: 训练和验证数据

**返回:**
- `dict`: 包含模型和权重的字典

## 评估指标模块

### `calculate_metrics()`

计算预测性能指标。

**参数:**
- `y_true` (array-like): 真实值
- `y_pred` (array-like): 预测值
- `metrics` (list, 可选): 指标列表，默认['rmse', 'mae', 'mape', 'r2']

**返回:**
- `dict`: 指标结果字典

**可用指标:**
- `rmse`: 均方根误差
- `mae`: 平均绝对误差
- `mape`: 平均绝对百分比误差
- `r2`: 决定系数
- `smape`: 对称平均绝对百分比误差

### `cross_validate_timeseries()`

时间序列交叉验证。

**参数:**
- `model` (object): 模型对象
- `X`, `y`: 特征和目标数据
- `cv_splits` (int, 可选): 交叉验证折数，默认5
- `scoring` (str, 可选): 评估指标，默认'rmse'

**返回:**
- `dict`: 交叉验证结果

### `plot_learning_curve()`

绘制学习曲线。

**参数:**
- `model` (object): 模型对象
- `X_train`, `y_train`: 训练数据
- `X_val`, `y_val`: 验证数据
- `train_sizes` (array-like, 可选): 训练集大小范围

**返回:**
- `matplotlib.figure.Figure`: 图像对象

## 可视化模块

### `plot_price_analysis()`

绘制价格分析图表。

**参数:**
- `data` (pandas.DataFrame): 价格数据
- `price_col` (str, 可选): 价格列名，默认'price'
- `timestamp_col` (str, 可选): 时间列名，默认'timestamp'

**返回:**
- `matplotlib.figure.Figure`: 图像对象

### `plot_prediction_results()`

绘制预测结果分析图。

**参数:**
- `y_true`, `y_pred`: 真实值和预测值
- `model_name` (str, 可选): 模型名称
- `save_path` (str, 可选): 保存路径

**返回:**
- `matplotlib.figure.Figure`: 图像对象

### `plot_feature_importance()`

绘制特征重要性图。

**参数:**
- `model` (object): 已训练的模型
- `feature_names` (list): 特征名称列表
- `top_k` (int, 可选): 显示前k个重要特征，默认20

**返回:**
- `matplotlib.figure.Figure`: 图像对象

### `plot_correlation_matrix()`

绘制特征相关性热力图。

**参数:**
- `data` (pandas.DataFrame): 特征数据
- `method` (str, 可选): 相关性计算方法，默认'pearson'
- `figsize` (tuple, 可选): 图像大小，默认(10, 8)

**返回:**
- `matplotlib.figure.Figure`: 图像对象

## 实用工具模块

### `save_model()`

保存训练好的模型。

**参数:**
- `model` (object): 模型对象
- `file_path` (str): 保存路径
- `model_type` (str): 模型类型

### `load_model()`

加载已保存的模型。

**参数:**
- `file_path` (str): 模型文件路径
- `model_type` (str): 模型类型

**返回:**
- `object`: 模型对象

### `export_predictions()`

导出预测结果。

**参数:**
- `predictions` (array-like): 预测结果
- `timestamps` (array-like): 时间戳
- `file_path` (str): 导出文件路径
- `format` (str, 可选): 文件格式 ['csv', 'json', 'excel']

## 配置管理

### `load_config()`

加载配置文件。

**参数:**
- `config_path` (str): 配置文件路径
- `config_type` (str, 可选): 配置文件类型，默认'yaml'

**返回:**
- `dict`: 配置字典

### `validate_config()`

验证配置文件有效性。

**参数:**
- `config` (dict): 配置字典

**返回:**
- `bool`: 是否有效

## 异常类

### `DataValidationError`

数据验证异常。

### `ModelTrainingError`

模型训练异常。

### `PredictionError`

预测异常。

## 使用示例

### 完整流程示例

```python
from src.data_processing import load_electricity_data, data_quality_check
from src.feature_engineering import create_time_features, create_lag_features
from src.model_training import EnsembleTrainer
from src.evaluation import calculate_metrics
from src.visualization import plot_prediction_results

# 1. 数据加载
data = load_electricity_data('data/electricity_price.csv')

# 2. 数据质量检查
quality_report = data_quality_check(data)
print(quality_report)

# 3. 特征工程
data = create_time_features(data)
data = create_lag_features(data, 'price')

# 4. 数据分割
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data = data[train_size:]

# 5. 模型训练
trainer = EnsembleTrainer()
models = trainer.train_stacking(train_data.drop('price', axis=1), train_data['price'])

# 6. 预测
predictions = trainer.predict(test_data.drop('price', axis=1))

# 7. 评估
metrics = calculate_metrics(test_data['price'], predictions)
print(metrics)

# 8. 可视化
plot_prediction_results(test_data['price'], predictions)
```

## 版本兼容性

- Python: 3.8+
- pandas: 1.3.0+
- numpy: 1.21.0+
- scikit-learn: 1.0.0+
- lightgbm: 3.2.0+

## 注意事项

1. 所有时间序列相关的函数都假设数据已按时间排序
2. 特征工程函数会修改输入的DataFrame，建议先复制
3. 模型训练可能需要较大内存，建议至少8GB
4. 交叉验证使用时间序列分割，不会用未来数据预测过去