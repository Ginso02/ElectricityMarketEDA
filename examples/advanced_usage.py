"""
电力价格预测系统 - 高级用法示例

这个示例展示了电力价格预测系统的高级功能，包括：
- 自定义特征工程
- 超参数优化
- 集成学习
- 模型解释性分析
- 在线学习和模型更新
"""

import pandas as pd
import numpy as np
import warnings
import yaml
from pathlib import Path

warnings.filterwarnings('ignore')

class AdvancedElectricityPredictor:
    """高级电力价格预测器"""
    
    def __init__(self, config_path=None):
        """初始化预测器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self.load_config(config_path)
        self.models = {}
        self.feature_importance = {}
        self.performance_history = []
        
    def load_config(self, config_path):
        """加载配置文件"""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        else:
            # 默认配置
            return {
                'feature_engineering': {
                    'lag_periods': [1, 2, 3, 6, 12, 24, 48, 168],
                    'rolling_windows': [3, 6, 12, 24, 72, 168],
                    'fourier_periods': [24, 168, 8760],
                    'enable_target_encoding': True,
                    'enable_interactions': True
                },
                'model_params': {
                    'lightgbm': {
                        'objective': 'regression',
                        'metric': 'rmse',
                        'num_leaves': 64,
                        'learning_rate': 0.05,
                        'feature_fraction': 0.9,
                        'bagging_fraction': 0.9,
                        'reg_alpha': 0.1,
                        'reg_lambda': 0.1,
                        'random_state': 42,
                        'verbosity': -1
                    }
                },
                'ensemble': {
                    'use_stacking': True,
                    'use_blending': True,
                    'cv_folds': 5
                },
                'optimization': {
                    'n_trials': 100,
                    'timeout': 3600
                }
            }
    
    def advanced_feature_engineering(self, data):
        """高级特征工程"""
        print("开始高级特征工程...")
        
        df = data.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # 1. 基础时间特征
        df = self._create_time_features(df)
        
        # 2. 滞后特征和滚动统计
        df = self._create_lag_and_rolling_features(df)
        
        # 3. 傅里叶变换特征
        if self.config['feature_engineering']['fourier_periods']:
            df = self._create_fourier_features(df)
        
        # 4. 目标编码（如果有类别特征）
        if self.config['feature_engineering']['enable_target_encoding']:
            df = self._create_target_encoding(df)
        
        # 5. 交叉特征
        if self.config['feature_engineering']['enable_interactions']:
            df = self._create_interaction_features(df)
        
        # 6. 技术指标特征
        df = self._create_technical_indicators(df)
        
        # 7. 异常检测特征
        df = self._create_anomaly_features(df)
        
        print(f"特征工程完成，最终特征数: {df.shape[1]}")
        return df
    
    def _create_time_features(self, df):
        """创建时间特征"""
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # 周期性编码
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # 季节特征
        df['season'] = df['month'] % 12 // 3
        
        # 工作日/节假日特征（简化版本）
        df['is_business_hour'] = ((df['hour'] >= 9) & (df['hour'] <= 17) & (df['day_of_week'] < 5)).astype(int)
        
        return df
    
    def _create_lag_and_rolling_features(self, df):
        """创建滞后和滚动统计特征"""
        lags = self.config['feature_engineering']['lag_periods']
        windows = self.config['feature_engineering']['rolling_windows']
        
        # 滞后特征
        for lag in lags:
            df[f'price_lag_{lag}'] = df['price'].shift(lag)
            if 'demand' in df.columns:
                df[f'demand_lag_{lag}'] = df['demand'].shift(lag)
        
        # 滚动统计特征
        for window in windows:
            df[f'price_roll_mean_{window}'] = df['price'].rolling(window).mean()
            df[f'price_roll_std_{window}'] = df['price'].rolling(window).std()
            df[f'price_roll_min_{window}'] = df['price'].rolling(window).min()
            df[f'price_roll_max_{window}'] = df['price'].rolling(window).max()
            df[f'price_roll_skew_{window}'] = df['price'].rolling(window).skew()
            
            # 相对位置特征
            df[f'price_roll_rank_{window}'] = df['price'].rolling(window).rank() / window
        
        # 差分特征
        df['price_diff_1'] = df['price'].diff(1)
        df['price_diff_24'] = df['price'].diff(24)
        df['price_pct_change_1'] = df['price'].pct_change(1)
        df['price_pct_change_24'] = df['price'].pct_change(24)
        
        return df
    
    def _create_fourier_features(self, df):
        """创建傅里叶变换特征"""
        periods = self.config['feature_engineering']['fourier_periods']
        
        # 创建小时索引
        df['hour_index'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds() / 3600
        
        for period in periods:
            for n in range(1, 4):  # 使用前3个傅里叶项
                df[f'fourier_sin_{period}_{n}'] = np.sin(2 * np.pi * n * df['hour_index'] / period)
                df[f'fourier_cos_{period}_{n}'] = np.cos(2 * np.pi * n * df['hour_index'] / period)
        
        df.drop('hour_index', axis=1, inplace=True)
        return df
    
    def _create_target_encoding(self, df):
        """创建目标编码特征"""
        # 简化的目标编码，实际应用中需要使用K折交叉验证
        categorical_cols = ['hour', 'day_of_week', 'month', 'season']
        
        for col in categorical_cols:
            if col in df.columns:
                # 全局均值编码（简化版本）
                global_mean = df['price'].mean()
                target_mean = df.groupby(col)['price'].mean()
                df[f'{col}_target_encoded'] = df[col].map(target_mean).fillna(global_mean)
                
                # 计数编码
                counts = df[col].value_counts()
                df[f'{col}_count'] = df[col].map(counts)
        
        return df
    
    def _create_interaction_features(self, df):
        """创建交叉特征"""
        # 选择重要的数值特征进行交叉
        numerical_cols = ['hour', 'day_of_week', 'month', 'price_lag_1', 'price_lag_24']
        
        # 两两交叉
        for i, col1 in enumerate(numerical_cols):
            if col1 in df.columns:
                for col2 in numerical_cols[i+1:]:
                    if col2 in df.columns:
                        # 乘积特征
                        df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                        
                        # 比值特征（避免除零）
                        df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-8)
        
        # 与温度的交叉（如果有温度数据）
        if 'temperature' in df.columns:
            df['temp_x_hour'] = df['temperature'] * df['hour']
            df['temp_x_season'] = df['temperature'] * df['season']
        
        return df
    
    def _create_technical_indicators(self, df):
        """创建技术指标特征"""
        # 简单移动平均线
        df['sma_12'] = df['price'].rolling(12).mean()
        df['sma_24'] = df['price'].rolling(24).mean()
        
        # 指数移动平均线
        df['ema_12'] = df['price'].ewm(span=12).mean()
        df['ema_24'] = df['price'].ewm(span=24).mean()
        
        # 布林带
        rolling_mean = df['price'].rolling(24).mean()
        rolling_std = df['price'].rolling(24).std()
        df['bollinger_upper'] = rolling_mean + (rolling_std * 2)
        df['bollinger_lower'] = rolling_mean - (rolling_std * 2)
        df['bollinger_ratio'] = (df['price'] - rolling_mean) / (2 * rolling_std)
        
        # RSI指标
        delta = df['price'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        return df
    
    def _create_anomaly_features(self, df):
        """创建异常检测特征"""
        # Z-score异常检测
        rolling_mean = df['price'].rolling(24).mean()
        rolling_std = df['price'].rolling(24).std()
        df['price_zscore'] = (df['price'] - rolling_mean) / rolling_std
        df['is_anomaly_zscore'] = (abs(df['price_zscore']) > 3).astype(int)
        
        # IQR异常检测
        Q1 = df['price'].rolling(168).quantile(0.25)  # 一周窗口
        Q3 = df['price'].rolling(168).quantile(0.75)
        IQR = Q3 - Q1
        df['is_anomaly_iqr'] = ((df['price'] < (Q1 - 1.5 * IQR)) | 
                               (df['price'] > (Q3 + 1.5 * IQR))).astype(int)
        
        return df
    
    def hyperparameter_optimization(self, X_train, y_train, X_val, y_val):
        """超参数优化"""
        print("开始超参数优化...")
        
        try:
            import optuna
        except ImportError:
            print("Optuna未安装，跳过超参数优化")
            return self.config['model_params']['lightgbm']
        
        def objective(trial):
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 10, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
                'random_state': 42,
                'verbosity': -1
            }
            
            try:
                import lightgbm as lgb
                train_data = lgb.Dataset(X_train, label=y_train)
                val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
                
                model = lgb.train(
                    params,
                    train_data,
                    num_boost_round=300,
                    valid_sets=[val_data],
                    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
                )
                
                y_pred = model.predict(X_val)
                rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))
                
                return rmse
                
            except Exception as e:
                print(f"优化过程中出现错误: {e}")
                return float('inf')
        
        study = optuna.create_study(direction='minimize')
        study.optimize(
            objective, 
            n_trials=self.config['optimization']['n_trials'],
            timeout=self.config['optimization'].get('timeout', 3600)
        )
        
        print(f"最佳RMSE: {study.best_value:.6f}")
        print(f"最佳参数: {study.best_params}")
        
        # 更新配置
        best_params = study.best_params
        best_params.update({
            'objective': 'regression',
            'metric': 'rmse',
            'random_state': 42,
            'verbosity': -1
        })
        
        return best_params
    
    def train_ensemble_models(self, X_train, y_train, X_val=None, y_val=None):
        """训练集成模型"""
        print("开始训练集成模型...")
        
        models = {}
        
        # 1. LightGBM
        try:
            import lightgbm as lgb
            
            # 如果有验证集，使用优化过的参数
            if X_val is not None and y_val is not None:
                params = self.hyperparameter_optimization(X_train, y_train, X_val, y_val)
            else:
                params = self.config['model_params']['lightgbm']
            
            train_data = lgb.Dataset(X_train, label=y_train)
            if X_val is not None:
                val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
                model = lgb.train(
                    params,
                    train_data,
                    num_boost_round=1000,
                    valid_sets=[val_data],
                    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
                )
            else:
                model = lgb.train(params, train_data, num_boost_round=500)
            
            models['lightgbm'] = model
            print("✓ LightGBM训练完成")
            
        except ImportError:
            print("⚠ LightGBM未安装")
        
        # 2. XGBoost
        try:
            import xgboost as xgb
            
            model = xgb.XGBRegressor(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0
            )
            model.fit(X_train, y_train)
            models['xgboost'] = model
            print("✓ XGBoost训练完成")
            
        except ImportError:
            print("⚠ XGBoost未安装")
        
        # 3. CatBoost
        try:
            import catboost as cb
            
            model = cb.CatBoostRegressor(
                iterations=500,
                depth=6,
                learning_rate=0.05,
                random_seed=42,
                verbose=False
            )
            model.fit(X_train, y_train)
            models['catboost'] = model
            print("✓ CatBoost训练完成")
            
        except ImportError:
            print("⚠ CatBoost未安装")
        
        # 4. 线性模型
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', Ridge(alpha=1.0, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        models['ridge'] = pipeline
        print("✓ Ridge回归训练完成")
        
        # 5. 随机森林
        from sklearn.ensemble import RandomForestRegressor
        
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        models['random_forest'] = model
        print("✓ 随机森林训练完成")
        
        self.models = models
        return models
    
    def create_ensemble_prediction(self, X_test, method='stacking'):
        """创建集成预测"""
        if not self.models:
            raise ValueError("请先训练模型")
        
        # 生成基础预测
        base_predictions = {}
        for name, model in self.models.items():
            try:
                if name == 'lightgbm':
                    pred = model.predict(X_test)
                elif name == 'xgboost':
                    pred = model.predict(X_test)
                elif name == 'catboost':
                    pred = model.predict(X_test)
                else:
                    pred = model.predict(X_test)
                
                base_predictions[name] = pred
                
            except Exception as e:
                print(f"模型 {name} 预测失败: {e}")
                continue
        
        if method == 'simple_average':
            # 简单平均
            predictions = np.array(list(base_predictions.values()))
            return np.mean(predictions, axis=0)
        
        elif method == 'weighted_average':
            # 加权平均（可以基于验证集性能确定权重）
            weights = {
                'lightgbm': 0.3,
                'xgboost': 0.25,
                'catboost': 0.25,
                'ridge': 0.1,
                'random_forest': 0.1
            }
            
            weighted_pred = np.zeros(X_test.shape[0])
            total_weight = 0
            
            for name, pred in base_predictions.items():
                if name in weights:
                    weighted_pred += pred * weights[name]
                    total_weight += weights[name]
            
            return weighted_pred / total_weight if total_weight > 0 else weighted_pred
        
        else:  # stacking
            # 简化的Stacking（实际应用中需要单独的验证集）
            meta_features = np.column_stack(list(base_predictions.values()))
            
            from sklearn.linear_model import Ridge
            meta_model = Ridge(alpha=0.1)
            
            # 这里应该使用独立的验证集训练meta模型
            # 为了演示，我们直接返回加权平均
            return self.create_ensemble_prediction(X_test, 'weighted_average')
    
    def model_interpretation(self, X_test, y_test):
        """模型解释性分析"""
        print("开始模型解释性分析...")
        
        interpretation_results = {}
        
        # 1. 特征重要性分析
        if 'lightgbm' in self.models:
            model = self.models['lightgbm']
            feature_importance = dict(zip(X_test.columns, model.feature_importance()))
            interpretation_results['feature_importance'] = feature_importance
            
            # 显示Top 10重要特征
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            print("\nTop 10重要特征:")
            for i, (feature, importance) in enumerate(sorted_features[:10], 1):
                print(f"{i:2d}. {feature:<30}: {importance:>8.2f}")
        
        # 2. SHAP值分析（如果有SHAP库）
        try:
            import shap
            
            if 'lightgbm' in self.models:
                explainer = shap.TreeExplainer(self.models['lightgbm'])
                shap_values = explainer.shap_values(X_test.iloc[:100])  # 只分析前100个样本
                
                interpretation_results['shap_values'] = shap_values
                print("✓ SHAP分析完成")
                
                # 保存SHAP图（需要matplotlib）
                try:
                    import matplotlib.pyplot as plt
                    
                    # 特征重要性图
                    shap.summary_plot(shap_values, X_test.iloc[:100], 
                                     plot_type="bar", show=False)
                    plt.savefig('shap_importance.png', dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    # 详细SHAP图
                    shap.summary_plot(shap_values, X_test.iloc[:100], show=False)
                    plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    print("✓ SHAP图表已保存")
                    
                except ImportError:
                    print("⚠ matplotlib未安装，跳过图表保存")
                
        except ImportError:
            print("⚠ SHAP库未安装，跳过SHAP分析")
        
        # 3. 部分依赖图分析
        try:
            from sklearn.inspection import partial_dependence
            
            if 'random_forest' in self.models:
                model = self.models['random_forest']
                
                # 选择重要特征进行分析
                important_features = ['price_lag_1', 'price_lag_24', 'hour', 'day_of_week']
                available_features = [f for f in important_features if f in X_test.columns]
                
                if available_features:
                    pd_results = partial_dependence(
                        model, X_test, features=available_features[:2],  # 只分析前2个特征
                        kind='average'
                    )
                    interpretation_results['partial_dependence'] = pd_results
                    print("✓ 部分依赖分析完成")
        
        except Exception as e:
            print(f"⚠ 部分依赖分析失败: {e}")
        
        return interpretation_results
    
    def online_learning_update(self, X_new, y_new):
        """在线学习模型更新"""
        print("执行在线学习更新...")
        
        # 检查数据质量
        if len(X_new) < 24:  # 至少需要24小时数据
            print("⚠ 数据量不足，跳过更新")
            return
        
        # 计算当前性能
        if 'lightgbm' in self.models and len(X_new) > 0:
            current_pred = self.models['lightgbm'].predict(X_new)
            current_rmse = np.sqrt(np.mean((y_new - current_pred) ** 2))
            
            # 记录性能历史
            self.performance_history.append({
                'timestamp': pd.Timestamp.now(),
                'rmse': current_rmse,
                'data_size': len(X_new)
            })
            
            print(f"当前模型RMSE: {current_rmse:.4f}")
            
            # 判断是否需要重训练
            if len(self.performance_history) > 7:  # 有足够的历史数据
                recent_rmse = [h['rmse'] for h in self.performance_history[-7:]]
                avg_rmse = np.mean(recent_rmse)
                
                if current_rmse > avg_rmse * 1.1:  # 性能下降超过10%
                    print("检测到性能下降，建议重新训练模型")
                    return True  # 需要重训练
        
        print("✓ 模型性能稳定")
        return False  # 不需要重训练
    
    def save_models(self, save_dir='models'):
        """保存训练好的模型"""
        from pathlib import Path
        import pickle
        import joblib
        
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        for name, model in self.models.items():
            try:
                if name == 'lightgbm':
                    model.save_model(str(save_path / f'{name}_model.txt'))
                elif name in ['xgboost', 'catboost']:
                    model.save_model(str(save_path / f'{name}_model.bin'))
                else:
                    # sklearn模型
                    joblib.dump(model, save_path / f'{name}_model.pkl')
                
                print(f"✓ {name} 模型已保存")
            
            except Exception as e:
                print(f"⚠ 保存 {name} 模型失败: {e}")
        
        # 保存配置和其他信息
        with open(save_path / 'config.yaml', 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"✓ 所有模型已保存到 {save_dir}")

def main():
    """高级用法示例主函数"""
    print("=== 电力价格预测系统 - 高级用法演示 ===")
    
    # 1. 初始化高级预测器
    print("\n1. 初始化高级预测器...")
    predictor = AdvancedElectricityPredictor()
    
    # 2. 生成或加载数据
    print("\n2. 准备数据...")
    try:
        data = pd.read_csv('../data/electricity_price_parsed.csv')
        print(f"✓ 数据加载成功，形状: {data.shape}")
    except:
        print("⚠ 数据文件未找到，生成示例数据...")
        data = generate_advanced_sample_data()
    
    # 3. 高级特征工程
    print("\n3. 执行高级特征工程...")
    data_with_features = predictor.advanced_feature_engineering(data)
    
    # 4. 数据分割
    print("\n4. 分割数据...")
    train_size = int(len(data_with_features) * 0.7)
    val_size = int(len(data_with_features) * 0.15)
    
    train_data = data_with_features[:train_size]
    val_data = data_with_features[train_size:train_size+val_size]
    test_data = data_with_features[train_size+val_size:]
    
    feature_cols = [col for col in data_with_features.columns 
                   if col not in ['timestamp', 'price']]
    
    X_train = train_data[feature_cols].fillna(0)
    y_train = train_data['price']
    X_val = val_data[feature_cols].fillna(0)
    y_val = val_data['price']
    X_test = test_data[feature_cols].fillna(0)
    y_test = test_data['price']
    
    print(f"✓ 训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")
    
    # 5. 训练集成模型
    print("\n5. 训练集成模型...")
    models = predictor.train_ensemble_models(X_train, y_train, X_val, y_val)
    
    # 6. 生成集成预测
    print("\n6. 生成集成预测...")
    predictions = predictor.create_ensemble_prediction(X_test, method='weighted_average')
    
    # 7. 评估性能
    print("\n7. 评估模型性能...")
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
    r2 = r2_score(y_test, predictions)
    
    print(f"✓ 集成模型性能:")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE:  {mae:.4f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   R²:   {r2:.4f}")
    
    # 8. 模型解释性分析
    print("\n8. 执行模型解释性分析...")
    interpretation = predictor.model_interpretation(X_test, y_test)
    
    # 9. 在线学习演示
    print("\n9. 在线学习演示...")
    # 使用测试集的一部分模拟新数据
    X_new = X_test.iloc[-48:]  # 最后48小时
    y_new = y_test.iloc[-48:]
    need_retrain = predictor.online_learning_update(X_new, y_new)
    
    if need_retrain:
        print("模型需要重新训练")
    else:
        print("模型性能良好，无需重训练")
    
    # 10. 保存模型
    print("\n10. 保存模型...")
    predictor.save_models('advanced_models')
    
    print("\n=== 高级用法演示完成 ===")
    print("生成的文件:")
    print("- advanced_models/: 保存的模型文件")
    print("- shap_importance.png: SHAP特征重要性图（如果有SHAP库）")
    print("- shap_summary.png: SHAP详细分析图（如果有SHAP库）")

def generate_advanced_sample_data():
    """生成高级示例数据"""
    np.random.seed(42)
    
    # 生成更复杂的模拟数据
    dates = pd.date_range('2022-01-01', '2023-12-31 23:00:00', freq='H')
    n_samples = len(dates)
    
    # 复杂的价格模式
    hours = dates.hour
    days = dates.dayofyear
    dow = dates.dayofweek
    
    # 多层次周期性
    yearly_trend = 200 + 30 * np.sin(2 * np.pi * days / 365)
    daily_pattern = 40 * np.sin(2 * np.pi * hours / 24) + 20 * np.sin(4 * np.pi * hours / 24)
    weekly_pattern = 15 * np.sin(2 * np.pi * dow / 7)
    
    # 季节性变化
    seasonal_factor = 1 + 0.3 * np.cos(2 * np.pi * days / 365)
    
    # 随机冲击
    shocks = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    shock_magnitude = np.random.normal(0, 50, n_samples) * shocks
    
    # 合成价格
    price = (yearly_trend + daily_pattern + weekly_pattern) * seasonal_factor + shock_magnitude
    price += np.random.normal(0, 10, n_samples)  # 基础噪声
    price = np.maximum(price, 30)  # 最低价格
    
    # 相关变量
    demand = 1000 + 300 * np.sin(2 * np.pi * hours / 24) + 100 * np.sin(2 * np.pi * days / 365)
    demand += np.random.normal(0, 50, n_samples)
    
    supply = demand * (1.1 + 0.1 * np.random.randn(n_samples))
    
    temperature = 15 + 15 * np.sin(2 * np.pi * days / 365) + 5 * np.sin(2 * np.pi * hours / 24)
    temperature += np.random.normal(0, 3, n_samples)
    
    humidity = 60 + 20 * np.sin(2 * np.pi * days / 365 + np.pi/2)
    humidity += np.random.normal(0, 5, n_samples)
    humidity = np.clip(humidity, 20, 95)
    
    return pd.DataFrame({
        'timestamp': dates,
        'price': price,
        'demand': demand,
        'supply': supply,
        'temperature': temperature,
        'humidity': humidity
    })

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 运行过程中出现错误: {e}")
        print("\n💡 请确保:")
        print("1. 已安装所有必需的依赖库")
        print("2. 数据文件路径正确")
        print("3. 有足够的内存和计算资源")
        
    input("\n按Enter键退出...")