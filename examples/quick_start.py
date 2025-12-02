"""
电力价格预测系统 - 快速开始示例

这个示例展示了如何快速使用电力价格预测系统进行基本的价格预测。
只需要几行代码就可以完成从数据加载到模型预测的全流程。
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def main():
    print("电力价格预测系统 - 快速开始")
    print("=" * 50)
    
    # 1. 加载数据
    print("步骤1: 加载电力价格数据...")
    try:
        # 如果你有自己的数据，请替换为你的数据路径
        data = pd.read_csv('../data/electricity_price_parsed.csv')
        print(f"✓ 数据加载成功！数据形状: {data.shape}")
        print(f"✓ 时间范围: {data['timestamp'].min()} 到 {data['timestamp'].max()}")
    except FileNotFoundError:
        print("数据文件未找到，请确认数据路径正确")
        print("你可以使用示例数据生成器创建测试数据")
        data = generate_sample_data()
        print("✓ 已生成示例数据用于演示")
    
    # 2. 快速数据预处理
    print("\n步骤2: 数据预处理...")
    data_processed = quick_preprocessing(data)
    print(f"✓ 预处理完成！特征数量: {data_processed.shape[1]}")
    
    # 3. 数据分割
    print("\n步骤3: 分割训练集和测试集...")
    X_train, X_test, y_train, y_test = split_data(data_processed)
    print(f"✓ 训练集大小: {X_train.shape}")
    print(f"✓ 测试集大小: {X_test.shape}")
    
    # 4. 快速建模
    print("\n步骤4: 训练预测模型...")
    model = train_quick_model(X_train, y_train)
    print("✓ 模型训练完成！")
    
    # 5. 预测和评估
    print("\n步骤5: 进行预测和评估...")
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    
    print(f"✓ 预测完成！性能指标:")
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAE:  {metrics['mae']:.4f}")
    print(f"   MAPE: {metrics['mape']:.2f}%")
    print(f"   R²:   {metrics['r2']:.4f}")
    
    # 6. 保存结果
    print("\n步骤6: 保存预测结果...")
    save_results(y_test, y_pred, metrics)
    print("✓ 结果已保存到 quick_start_results.csv")
    
    # 7. 可视化（可选）
    print("\n步骤7: 生成预测结果图表...")
    try:
        create_quick_visualization(y_test, y_pred)
        print("✓ 图表已保存到 quick_start_plot.png")
    except ImportError:
        print("缺少可视化库，跳过图表生成")
    
    print("\n快速开始完成！")
    print("接下来你可以:")
    print("   - 查看 advanced_usage.py 了解更多高级功能")
    print("   - 运行完整的 EDA.ipynb 获得最佳性能")
    print("   - 自定义特征工程提升预测精度")

def generate_sample_data():
    """生成示例数据用于演示"""
    np.random.seed(42)
    
    # 生成一年的小时数据
    dates = pd.date_range('2023-01-01', '2023-12-31 23:00:00', freq='H')
    n_samples = len(dates)
    
    # 模拟电力价格模式
    hours = dates.hour
    days = dates.dayofyear
    
    # 基础价格趋势
    base_price = 200 + 50 * np.sin(2 * np.pi * days / 365)  # 年度季节性
    
    # 日内周期
    daily_pattern = 30 * np.sin(2 * np.pi * hours / 24)
    
    # 周内周期
    weekly_pattern = 20 * np.sin(2 * np.pi * dates.dayofweek / 7)
    
    # 随机噪声
    noise = np.random.normal(0, 15, n_samples)
    
    # 合成价格
    price = base_price + daily_pattern + weekly_pattern + noise
    price = np.maximum(price, 50)  # 最低价格限制
    
    # 创建DataFrame
    data = pd.DataFrame({
        'timestamp': dates,
        'price': price,
        'demand': 1000 + 200 * np.sin(2 * np.pi * hours / 24) + np.random.normal(0, 50, n_samples),
        'supply': 1200 + np.random.normal(0, 100, n_samples),
        'temperature': 20 + 10 * np.sin(2 * np.pi * days / 365) + np.random.normal(0, 5, n_samples),
        'humidity': 60 + 20 * np.sin(2 * np.pi * days / 365 + np.pi/2) + np.random.normal(0, 10, n_samples)
    })
    
    return data

def quick_preprocessing(data):
    """快速数据预处理"""
    df = data.copy()
    
    # 确保timestamp是datetime类型
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 基础时间特征
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    
    # 周期性编码
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # 基础滞后特征
    df['price_lag1'] = df['price'].shift(1)
    df['price_lag24'] = df['price'].shift(24)
    
    # 滚动特征
    df['price_roll_mean_24'] = df['price'].rolling(24).mean()
    df['price_roll_std_24'] = df['price'].rolling(24).std()
    
    # 供需比
    if 'demand' in df.columns and 'supply' in df.columns:
        df['supply_demand_ratio'] = df['supply'] / (df['demand'] + 1e-8)
    
    # 移除timestamp和原始价格列，保留其他特征
    feature_cols = [col for col in df.columns if col not in ['timestamp', 'price']]
    
    # 删除含有NaN的行
    df_clean = df[['price'] + feature_cols].dropna()
    
    return df_clean

def split_data(data, test_size=0.2):
    """分割数据为训练集和测试集"""
    # 按时间顺序分割（重要：时间序列不能随机分割）
    split_idx = int(len(data) * (1 - test_size))
    
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    
    feature_cols = [col for col in data.columns if col != 'price']
    
    X_train = train_data[feature_cols]
    y_train = train_data['price']
    X_test = test_data[feature_cols]
    y_test = test_data['price']
    
    return X_train, X_test, y_train, y_test

def train_quick_model(X_train, y_train):
    """训练快速模型（使用LightGBM）"""
    try:
        import lightgbm as lgb
        
        # 简单但有效的参数设置
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 64,
            'learning_rate': 0.1,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbosity': -1,
            'random_state': 42
        }
        
        # 创建数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # 训练模型
        model = lgb.train(
            params,
            train_data,
            num_boost_round=100,
            callbacks=[lgb.log_evaluation(0)]  # 静默训练
        )
        
        return model
        
    except ImportError:
        print("LightGBM未安装，使用随机森林替代")
        from sklearn.ensemble import RandomForestRegressor
        
        model = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        return model

def evaluate_model(y_true, y_pred):
    """评估模型性能"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    return {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2': r2
    }

def save_results(y_true, y_pred, metrics):
    """保存预测结果"""
    results_df = pd.DataFrame({
        'actual_price': y_true,
        'predicted_price': y_pred,
        'error': y_true - y_pred,
        'abs_error': np.abs(y_true - y_pred),
        'pct_error': (y_true - y_pred) / y_true * 100
    })
    
    # 保存详细结果
    results_df.to_csv('quick_start_results.csv', index=False)
    
    # 保存性能指标
    with open('quick_start_metrics.txt', 'w', encoding='utf-8') as f:
        f.write("电力价格预测 - 快速开始结果\n")
        f.write("=" * 40 + "\n")
        f.write(f"RMSE: {metrics['rmse']:.4f}\n")
        f.write(f"MAE:  {metrics['mae']:.4f}\n")
        f.write(f"MAPE: {metrics['mape']:.2f}%\n")
        f.write(f"R²:   {metrics['r2']:.4f}\n")
        f.write(f"样本数量: {len(y_true)}\n")

def create_quick_visualization(y_true, y_pred):
    """创建快速可视化"""
    try:
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 真实值vs预测值
        axes[0, 0].scatter(y_true, y_pred, alpha=0.6, s=20)
        axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('真实价格')
        axes[0, 0].set_ylabel('预测价格')
        axes[0, 0].set_title('真实值 vs 预测值')
        
        # 2. 时间序列对比
        sample_size = min(500, len(y_true))  # 只显示部分数据以免过于拥挤
        indices = range(sample_size)
        axes[0, 1].plot(indices, y_true.iloc[:sample_size], label='真实值', alpha=0.8)
        axes[0, 1].plot(indices, y_pred[:sample_size], label='预测值', alpha=0.8)
        axes[0, 1].set_xlabel('时间点')
        axes[0, 1].set_ylabel('价格')
        axes[0, 1].set_title('时间序列对比（前500个点）')
        axes[0, 1].legend()
        
        # 3. 误差分布
        errors = y_true - y_pred
        axes[1, 0].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[1, 0].set_xlabel('预测误差')
        axes[1, 0].set_ylabel('频数')
        axes[1, 0].set_title('误差分布')
        axes[1, 0].axvline(errors.mean(), color='red', linestyle='--', label=f'均值: {errors.mean():.2f}')
        axes[1, 0].legend()
        
        # 4. 误差vs预测值
        axes[1, 1].scatter(y_pred, errors, alpha=0.6, s=20)
        axes[1, 1].axhline(y=0, color='red', linestyle='--')
        axes[1, 1].set_xlabel('预测值')
        axes[1, 1].set_ylabel('预测误差')
        axes[1, 1].set_title('误差 vs 预测值')
        
        plt.tight_layout()
        plt.savefig('quick_start_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except ImportError:
        raise ImportError("需要matplotlib库来生成图表")

if __name__ == "__main__":
    print("运行快速开始示例...")
    print("如果你想了解更多功能，请查看:")
    print("- advanced_usage.py: 高级功能和自定义选项")
    print("- EDA.ipynb: 完整的分析和最佳性能模型")
    print("\n开始运行...\n")
    
    try:
        main()
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        print(" 请检查:")
        print("   1. 所需库是否已安装 (pip install -r requirements.txt)")
        print("   2. 数据文件是否存在")
        print("   3. Python版本是否为3.8+")
        
    input("\n按Enter键退出...")