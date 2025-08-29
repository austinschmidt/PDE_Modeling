from pde_data_generator import simple_diffusion, simple_kpz, simple_ks, simple_ch, simple_sh

import os
import random as rn 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk

import tensorflow as tf
from tensorflow import keras

from tensorflow.keras import regularizers
from tensorflow.keras import layers
from tensorflow.keras import utils
from tensorflow.keras.models import Model
from tensorflow.keras.constraints import MinMaxNorm

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

from math import sqrt

from itertools import product

EPOCHS=20
BATCH=512

#This is to prevent .loc warnings with pandas
pd.options.mode.chained_assignment = None  # default='warn'

def build_1D_model(num_channels):  
    
    input = layers.Input(shape=(num_channels))
    
    x = layers.Dense(32, activation='tanh')(input)
    x = layers.Dense(16, activation='tanh')(x)
    #x = layers.Dense(16, activation='relu')(x)
    #x = layers.Dense(8, activation='relu')(x)
    #x = layers.Dense(4, activation='relu')(x)
    x = layers.Dense(num_channels, activation='linear')(x)

    
    
    model = Model(input, x)

    print(model.summary())
    
    return model

def custom_loss(y_true, y_pred, lam):
    
    delta1 = keras.backend.abs(y_pred - y_true[:,0]) #obs
    delta2 = keras.backend.abs(y_pred - y_true[:,1]) #num
    
    #loss for coupled features
    
    coupled_loss =  tf.math.reduce_mean(  ((lam) * delta1) **2
                                        + ((1-lam)   * delta2) **2)     
        
    out_loss = coupled_loss

    return out_loss


def train_surrogate(model, df_X, df_Y, X_val, Y_val, primary_source='Observation', secondary_source='Model', 
                    difference=False, update_lam=True, epochs=10):
    
    EPOCHS=epochs
    #Random Seeding
    os.environ['PYTHONHASHSEED'] = '0'
    np.random.seed(42)
    rn.seed(42)
    tf.compat.v2.random.set_seed(42)
    
    initial = primary_source
    regularize = secondary_source
    
    # Custom training loop
    lam_val=0.5
    tune_lam = tf.Variable(lam_val, trainable=True, constraint=lambda t: tf.clip_by_value(t, 0, 1))

    # Use a gradient-based optimizer
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=0.001)
    lam_optimizer = tf.keras.optimizers.RMSprop(learning_rate=0.001)

    if(difference):
        x_train=np.array(df_X[initial+'_Diff'])
        y_train=np.array([df_Y[initial+'_Next_Diff'], df_Y[regularize+'_Next_Diff']]).astype(np.float32).T
    else:
        x_train=np.array(df_X[initial])
        y_train=np.array([df_Y[initial+'_Next'], df_Y[regularize+'_Next']]).astype(np.float32).T

        
    #Not setup to work with differenced data...
    if(X_val is not None):
        x_val=np.array(X_val[initial])
        y_val=np.array([Y_val[initial+'_Next'], Y_val[regularize+'_Next']]).astype(np.float32).T  
    
    
    # Create a TensorFlow Dataset
    dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    dataset = dataset.batch(BATCH)

    for epoch in range(EPOCHS):
        load=0
        for batch in dataset:
            x_batch, y_batch = batch
            with tf.GradientTape(persistent=True) as tape:
                y_pred = model(x_batch, training=True)
                lam_loss = custom_loss(y_batch, y_pred, tune_lam)
                model_loss = custom_loss(y_batch, y_pred, tune_lam)

            # Display a basic loading bar
            percent_complete = (load + 1) / (x_train.shape[0]/BATCH)*100
            loading_bar = '=' * int(50 * percent_complete)
            load=load+1

            print(f'Batch={round(percent_complete,2)}%; Loss={np.round(model_loss,5)}; Lambda={np.round(tune_lam.value(),5)} \t'
                  , end='\r', flush=True)

            # Update the model weights
            gradients = tape.gradient(model_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            # Update the hyperparameter
            if(update_lam==True):
                lam_gradients = tape.gradient(lam_loss, [tune_lam])
                lam_optimizer.apply_gradients(zip(lam_gradients, [tune_lam]))

        if(X_val is not None):
            val_pred = model(x_val, training=False)
            val_loss =  np.mean(np.abs(val_pred-y_val))   
            print(f"Epoch: {epoch}; Train Loss: {model_loss}; Validation Loss:{val_loss};  Lambda Values: {tune_lam.value()}")
        
        else:
            print(f"Epoch: {epoch}; Train Loss: {model_loss}; Lambda Values: {tune_lam.value()}")
            
    return model, model_loss, tune_lam


def get_pde_data(method='sh', dev=[0.01,0.01], grid_size=[128,128], num_observations=60):
    
    if method == 'sh':
        print(f"Running Simulation for Swift-Hohenberg with Noise Levels [{dev}]")
        df_original = simple_sh(rate=0.1, kc2=1.0, delta=1.0, 
                                grid_size=grid_size, initial_min=0.0, initial_max=1.0, t_range=100, random_seed=42, 
                                num_observations=num_observations, obs_mean=0, obs_std_dev=dev[0], model_mean=0, model_std_dev=dev[1], 
                                save=False, file_name=None)
        
    elif method == 'ks':
        print(f"Running Simulation for Kuramoto–Sivashinsky with Noise Levels [{dev}]")
        df_original = simple_ks(nu=0.8, 
                                grid_size=grid_size, initial_min=0.0, initial_max=1.0, t_range=100, random_seed=42, 
                                num_observations=num_observations, obs_mean=0, obs_std_dev=dev[0], model_mean=0, model_std_dev=dev[1], 
                                save=False, file_name=None)
        
    elif method == 'ch':
        print(f"Running Simulation for Cahn-Hilliard with Noise Levels [{dev}]")
        df_original = simple_ch(interface_width=1, 
                                grid_size=grid_size, initial_min=0.0, initial_max=1.0, t_range=100, random_seed=42, 
                                num_observations=num_observations, obs_mean=0, obs_std_dev=dev[0], model_mean=0, model_std_dev=dev[1], 
                                save=False, file_name=None)
        
    elif method == 'kpz':
        print(f"Running Simulation for Kardar–Parisi–Zhang with Noise Levels [{dev}]")
        df_original = simple_kpz(nu=0.5, lmbda=1.0,
                                grid_size=grid_size, initial_min=0.0, initial_max=1.0, t_range=100, random_seed=42, 
                                num_observations=num_observations, obs_mean=0, obs_std_dev=dev[0], model_mean=0, model_std_dev=dev[1], 
                                save=False, file_name=None)
        
    elif method == 'diff':
        print(f"Running Simulation for Simple Diffusion with Noise Levels [{dev}]")
        df_original = simple_diffusion(diffusivity=0.1,
                                grid_size=grid_size, initial_min=0.0, initial_max=1.0, t_range=100, random_seed=42, 
                                num_observations=num_observations, obs_mean=0, obs_std_dev=dev[0], model_mean=0, model_std_dev=dev[1], 
                                save=False, file_name=None)
        
    return df_original

    

def run_experiment(method='sh', obs_dev = [0.001, 0.01, 0.1, 1], mod_dev = [0.001, 0.01, 0.1, 1], 
                   primary_source='Observation', secondary_source='Model', normalize=True):

    mse_res = []
    mae_res = []
    lam_res = []
    loss_res = []

    dev_permutations = list(product(obs_dev, mod_dev))

    for dev in dev_permutations:

        #Random Seeding
        os.environ['PYTHONHASHSEED'] = '0'
        np.random.seed(111)
        rn.seed(111)
        tf.compat.v2.random.set_seed(111)
      
        df_original = get_pde_data(method=method, dev=dev)
        df=df_original.copy()

        print("Building Training and Test Data")
        df['True_Next'] =  df.groupby(['X','Y'])['True'].shift(-1)
        df['Observation_Next'] =  df.groupby(['X','Y'])['Observation'].shift(-1)
        df['Model_Next'] =  df.groupby(['X','Y'])['Model'].shift(-1)

        df = df.dropna()

        df_X = df[['Time', 'X', 'Y', 'True','Observation','Model']].copy()
        df_Y = df[['Time', 'X', 'Y', 'True_Next','Observation_Next','Model_Next']].copy()

        # Split the data into 80% training and 20% testing based on the "Time" axis
        X_train, X_test, Y_train, Y_test = train_test_split(df_X, df_Y, test_size=0.2, shuffle=False)
        
        # Do it again to get validation split also
        X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.25, shuffle=False)
        
        if(normalize):
            X_norm = ['True', 'Observation', 'Model']
            Y_norm = ['Observation_Next', 'Model_Next']
            
            x_scaler = sk.preprocessing.StandardScaler().fit(X_train[X_norm])
            y_scaler = sk.preprocessing.StandardScaler().fit(Y_train[Y_norm])
            pred_scaler = sk.preprocessing.StandardScaler().fit(np.array(Y_train[primary_source+'_Next']).reshape(-1, 1))

            X_train[X_norm] = x_scaler.transform(X_train[X_norm])
            X_test[X_norm] = x_scaler.transform(X_test[X_norm])
            X_val[X_norm] = x_scaler.transform(X_val[X_norm])
            
            Y_train[Y_norm] = y_scaler.transform(Y_train[Y_norm])
            Y_val[Y_norm] = y_scaler.transform(Y_val[Y_norm])
        
        print("Training Model")
        untrained_model = build_1D_model(num_channels=1)
        model, loss, lam = train_surrogate(untrained_model, X_train, Y_train, X_val, Y_val,
                                           primary_source=primary_source, secondary_source=secondary_source)

        lam_res.append(np.array(lam))
        loss_res.append(np.array(loss))

        print("\n")

        mse_all=0
        mae_all=0
        horizon=20
        prev_offset = 30

        print("Testing Surrogate Observation Performance")

        i=0
        for (x, y), group in Y_test.groupby(['X', 'Y']):
            print(f"Observation at ({x},{y})")
            
            predictions=[]
            x_test = X_test[(X_test['X'] == x) & (X_test['Y'] == y)]
            
            #Making predictions
            y_pred = model(np.array([x_test['True'].iloc[0]]))
            predictions.append(y_pred)
            
            for h in range(1,horizon):
                y_pred = model(np.array(y_pred))
                predictions.append(y_pred)

            #I think we only squeeze because there is one feature...
            predictions = np.squeeze(np.array(predictions))
            
            x_test = X_test[(X_test['X'] == x) & (X_test['Y'] == y)]
            x_prev = X_train[(X_train['X'] == x) & (X_train['Y'] == y)]
            x_val_prev=X_val[(X_val['X'] == x) & (X_val['Y'] == y)]
           
            if(normalize):
                #might only need to reshape b/c of one feature
                predictions = pred_scaler.inverse_transform(predictions.reshape(-1, 1))
                
                x_test[X_norm] = x_scaler.inverse_transform(x_test[X_norm])
                x_prev[X_norm] = x_scaler.inverse_transform(x_prev[X_norm])
                x_val_prev[X_norm] = x_scaler.inverse_transform(x_val_prev[X_norm])
                
                group[Y_norm] = y_scaler.inverse_transform(group[Y_norm])

            
            y_test = np.array(group['True_Next'])
            
            # Evaluate the model
            mse = mean_squared_error(y_test[:horizon], predictions)
            mae = mean_absolute_error(y_test[:horizon], predictions)

            print(f'Mean Squared Error: {mse}')
            print(f'Mean Absolute Error: {mae}')

            mse_all += mse 
            mae_all += mae

            if(i%10==0):
                #plt.plot(range(-(horizon+prev_offset), 0), x_prev['True'].iloc[-(horizon+prev_offset):],
                #         color='green', label='Previous Steps')
                
                plt.plot(range(-(len(x_prev+x_val_prev)),-(len(x_val_prev))), x_prev['True'], color='yellow', label='Training Steps')
                plt.plot(range(-(len(x_val_prev)),0), x_val_prev['True'], color='green', label='Validation Steps')
                
                #WE NEED X_VAL!!!!! THATS WHY THERE IS DISCONNECT NOW
                
                plt.scatter(0, x_test['True'].iloc[0], color='blue', label='Initial Value', marker='o')
                plt.plot(range(1,len(group)+1)[:horizon], predictions, color='red', label='Predicted Data')
                plt.plot(range(1,len(group)+1)[:horizon], y_test[:horizon], color='black', label='Actual Data')
                plt.legend() 
                plt.show()

                i=i+i

        avg_mse_all = mse_all/len(df_Y.groupby(["X", "Y"]))
        avg_mae_all = mae_all/len(df_Y.groupby(["X", "Y"]))
        mse_res.append(avg_mse_all)
        mae_res.append(avg_mae_all)
        print(f'Avg. Mean Squared Error:  {avg_mse_all}')
        print(f'Avg. Mean Absolute Error: {avg_mae_all}')

    results_df = pd.DataFrame({
        'PDE': [method for i in dev_permutations],
        'Obs_Dev': [dev[0] for dev in dev_permutations],
        'Mod_Dev': [dev[1] for dev in dev_permutations],
        'Lam_Res': lam_res,
        'Loss_Res': loss_res,
        'MSE_Res': mse_res,
        'MAE_Res': mae_res
        })

    return results_df




def run_simple_experiment(method='sh', obs_dev = [0.001, 0.01, 0.1, 1], mod_dev = [0.001, 0.01, 0.1, 1], 
                   num_observations=60, grid_size=[124,124], primary_source='Observation', secondary_source='Model', normalize=True):

    mse_res = []
    mae_res = []
    lam_res = []
    loss_res = []

    dev_permutations = list(product(obs_dev, mod_dev))

    for dev in dev_permutations:
     
        df_original = get_pde_data(method=method, dev=dev, num_observations=num_observations, grid_size=grid_size)
        df=df_original.copy()

        print("Building Training and Test Data")
        df['True_Next'] =  df.groupby(['X','Y'])['True'].shift(-1)
        df['Observation_Next'] =  df.groupby(['X','Y'])['Observation'].shift(-1)
        df['Model_Next'] =  df.groupby(['X','Y'])['Model'].shift(-1)

        df = df.dropna()

        df_X = df[['Time', 'X', 'Y', 'True','Observation','Model']].copy()
        df_Y = df[['Time', 'X', 'Y', 'True_Next','Observation_Next','Model_Next']].copy()

        X_train = df_X
        Y_train = df_Y
        
        if(normalize):
            X_norm = ['True', 'Observation', 'Model']
            Y_norm = ['Observation_Next', 'Model_Next']
            
            x_scaler = sk.preprocessing.StandardScaler().fit(X_train[X_norm])
            y_scaler = sk.preprocessing.StandardScaler().fit(Y_train[Y_norm])
            pred_scaler = sk.preprocessing.StandardScaler().fit(np.array(Y_train[primary_source+'_Next']).reshape(-1, 1))

            X_train[X_norm] = x_scaler.transform(X_train[X_norm])
            Y_train[Y_norm] = y_scaler.transform(Y_train[Y_norm])
        
        print("Training Model")
        untrained_model = build_1D_model(num_channels=1)
        model, loss, lam = train_surrogate(untrained_model, X_train, Y_train, None, None,
                                           primary_source=primary_source, secondary_source=secondary_source)

        lam_res.append(np.array(lam))
        loss_res.append(np.array(loss))

        print("\n")
        mse_all=0
        mae_all=0
        print("Testing Surrogate Observation Performance")

        i=0
        for (x, y), group in Y_train.groupby(['X', 'Y']):
            print(f"Observation at ({x},{y})")
            
            predictions=[]
            x_test = X_train[(X_train['X'] == x) & (X_train['Y'] == y)]
            
            #Making predictions
            y_pred = model(np.array(x_test['True']))
            predictions.append(y_pred)

            #I think we only squeeze because there is one feature...
            predictions = np.squeeze(np.array(predictions))
           
            if(normalize):
                #might only need to reshape b/c of one feature
                predictions = pred_scaler.inverse_transform(predictions.reshape(-1, 1))                
                x_test[X_norm] = x_scaler.inverse_transform(x_test[X_norm])
                group[Y_norm] = y_scaler.inverse_transform(group[Y_norm])

            y_test = np.array(group['True_Next'])
            
            # Evaluate the model
            mse = mean_squared_error(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)

            print(f'Mean Squared Error: {mse}')
            print(f'Mean Absolute Error: {mae}')

            mse_all += mse 
            mae_all += mae

            if(i%10==0):

                plt.plot(range(len(group)), predictions, color='red', label='Predicted Data')
                plt.plot(range(len(group)), y_test, color='black', label='Actual Data')
                plt.legend() 
                plt.show()

            i=i+1

        avg_mse_all = mse_all/len(df_Y.groupby(["X", "Y"]))
        avg_mae_all = mae_all/len(df_Y.groupby(["X", "Y"]))
        mse_res.append(avg_mse_all)
        mae_res.append(avg_mae_all)
        print(f'Avg. Mean Squared Error:  {avg_mse_all}')
        print(f'Avg. Mean Absolute Error: {avg_mae_all}')

    results_df = pd.DataFrame({
        'PDE': [method for i in dev_permutations],
        'Obs_Dev': [dev[0] for dev in dev_permutations],
        'Mod_Dev': [dev[1] for dev in dev_permutations],
        'Lam_Res': lam_res,
        'Loss_Res': loss_res,
        'MSE_Res': mse_res,
        'MAE_Res': mae_res
        })

    return results_df















def reserve_obs_experiment(method='sh', obs_dev = [0.001, 0.01, 0.1, 1], mod_dev = [0.001, 0.01, 0.1, 1], 
                           num_observations=60, reserved_obs=20, grid_size=[124,124], 
                           primary_source='Observation', secondary_source='Model', difference=False, update_lam=True, 
                           normalize=True, epochs=10,
                           alternate_test_inputs=True):

    mse_res = []
    mae_res = []
    lam_res = []
    loss_res = []
    
    avg_mse_per_ele = []
    avg_mae_per_ele = []
    
    dev_permutations = list(product(obs_dev, mod_dev))

    for dev in dev_permutations:
        
        sqr_per_ele = []
        abs_per_ele = []
       
        #Random Seeding
        os.environ['PYTHONHASHSEED'] = '0'
        np.random.seed(111)
        rn.seed(111)
        tf.compat.v2.random.set_seed(111)
      
        df_original = get_pde_data(method=method, dev=dev, num_observations=num_observations+reserved_obs, grid_size=grid_size)
        df=df_original.copy()

        print("Building Training and Test Data")
        df['True_Next'] =  df.groupby(['X','Y'])['True'].shift(-1)
        df['Observation_Next'] =  df.groupby(['X','Y'])['Observation'].shift(-1)
        df['Model_Next'] =  df.groupby(['X','Y'])['Model'].shift(-1)

        df = df.dropna()

        df_X = df[['Time', 'X', 'Y', 'True','Observation','Model']].copy()
        df_Y = df[['Time', 'X', 'Y', 'True_Next','Observation_Next','Model_Next']].copy()

        X_train = df_X
        Y_train = df_Y
        
        if(difference):
            # Calculate the differences between consecutive observations within each group
            X_train_diff = X_train.groupby(['X', 'Y']).diff()
            Y_train_diff = Y_train.groupby(['X', 'Y']).diff()

            # Rename the columns to indicate they represent differences
            X_train_diff.columns = [col + '_Diff' for col in X_train_diff.columns]
            Y_train_diff.columns = [col + '_Diff' for col in Y_train_diff.columns]

            # Add the differenced data back to the original DataFrame
            X_train_diff.reset_index(inplace=True)
            Y_train_diff.reset_index(inplace=True)
            X_train_diff = X_train_diff.drop(columns=['index'])  # Drop the 'index' column
            Y_train_diff = Y_train_diff.drop(columns=['index'])  # Drop the 'index' column

            X_train = pd.concat([X_train, X_train_diff], axis=1)
            Y_train = pd.concat([Y_train, Y_train_diff], axis=1)   
            
            X_train = X_train.dropna()
            Y_train = Y_train.dropna()
        
        #Need to pull out reserved_obs num of observations as reserved testing data
        # Perform groupby operation on columns 'X' and 'Y'
        X_grouped = X_train.groupby(['X', 'Y'])
        Y_grouped = Y_train.groupby(['X', 'Y'])
        
        # Get unique groups
        unique_groups = list(X_grouped.groups.keys())

        # Randomly select n unique groups
        random_groups = np.random.choice(len(unique_groups), size=reserved_obs, replace=False)

        # Extract groups corresponding to these selected indices
        sampled_groups = [unique_groups[idx] for idx in random_groups]

        # Extract rows corresponding to these selected groups
        sampled_X = pd.concat([X_grouped.get_group(group) for group in sampled_groups])
        sampled_Y = pd.concat([Y_grouped.get_group(group) for group in sampled_groups])

        # Reset index of sampled dataframes to ensure column names match
        X_test = sampled_X.reset_index()
        Y_test = sampled_Y.reset_index()
        
        # Remove sampled groups from the original DataFrame
        X_train = X_train[~X_train.set_index(['X', 'Y']).index.isin(X_test.set_index(['X', 'Y']).index)]
        Y_train = Y_train[~Y_train.set_index(['X', 'Y']).index.isin(Y_test.set_index(['X', 'Y']).index)]
        
        print(f"Training Data Shape: {X_train.shape}; Testing Data Shape: {X_test.shape}")
        
        if(normalize):
            if(difference):
                X_norm = ['True', 'Observation', 'Model', 'True_Diff', 'Observation_Diff', 'Model_Diff']
                Y_norm = ['Observation_Next', 'Model_Next','Observation_Next_Diff', 'Model_Next_Diff']
            else:
                X_norm = ['True', 'Observation', 'Model']
                Y_norm = ['Observation_Next', 'Model_Next']
            
            x_scaler = sk.preprocessing.StandardScaler().fit(X_train[X_norm])
            y_scaler = sk.preprocessing.StandardScaler().fit(Y_train[Y_norm])
            pred_scaler = sk.preprocessing.StandardScaler().fit(np.array(Y_train[primary_source+'_Next']).reshape(-1, 1))

            X_train[X_norm] = x_scaler.transform(X_train[X_norm])
            Y_train[Y_norm] = y_scaler.transform(Y_train[Y_norm])
            
            X_test[X_norm] = x_scaler.transform(X_test[X_norm])
        
        
        print("Training Model")
        untrained_model = build_1D_model(num_channels=1)
        model, loss, lam = train_surrogate(untrained_model, X_train, Y_train, None, None,
                                           primary_source=primary_source, secondary_source=secondary_source,
                                           difference=difference, update_lam=update_lam, epochs=epochs)

        lam_res.append(np.array(lam))
        loss_res.append(np.array(loss))

        print("\n")
        mse_all=0
        mae_all=0
        print("Testing Surrogate Observation Performance")

        i=0
        for (x, y), group in Y_test.groupby(['X', 'Y']):
            print(f"Observation at ({x},{y})")
            
            predictions=[]
            x_test = X_test[(X_test['X'] == x) & (X_test['Y'] == y)]
            
            #Making predictions
            if(alternate_test_inputs):
                if(lam>=0.5): 
                    print(f'Using {primary_source} as Initial Values')
                    y_pred = model(np.array(x_test[primary_source]))
                else:
                    print(f'Using {secondary_source} as Initial Values')
                    y_pred = model(np.array(x_test[secondary_source]))
            else:
                print(f'Using Ground Truth as Initial Values')
                y_pred = model(np.array(x_test['True']))
                
            predictions.append(y_pred)

            #I think we only squeeze because there is one feature...
            predictions = np.squeeze(np.array(predictions))
           
            if(normalize):
                #might only need to reshape b/c of one feature
                predictions = pred_scaler.inverse_transform(predictions.reshape(-1, 1))                
                x_test[X_norm] = x_scaler.inverse_transform(x_test[X_norm])
                group[Y_norm] = y_scaler.inverse_transform(group[Y_norm])

            if(difference):
                print(predictions.shape, x_test[primary_source].shape)
                predictions=predictions+np.array(x_test[primary_source])
                
            y_test = np.array(group['True_Next'])
            
            # Evaluate the model
            mse = sqrt(mean_squared_error(y_test, predictions))
            mae = mean_absolute_error(y_test, predictions)

            # Calculate absolute error per element for each pair
            sqr_per_ele.append(np.sqrt(np.square(predictions - y_test)))
            abs_per_ele.append(np.abs(predictions - y_test))
            
            print(f'Mean Squared Error: {mse}')
            print(f'Mean Absolute Error: {mae}')

            mse_all += mse 
            mae_all += mae

            plt.plot(range(len(group)), predictions, color='red', label='Predicted Data')
            plt.plot(range(len(group)), y_test, color='black', label='Actual Data')
            plt.legend() 
            plt.show()

        # Calculate the average error per timestep
        avg_mse_per_ele.append(np.mean(sqr_per_ele, axis=0))
        avg_mae_per_ele.append(np.mean(abs_per_ele, axis=0))
            
        avg_mse_all = mse_all/len(Y_test.groupby(["X", "Y"]))
        avg_mae_all = mae_all/len(Y_test.groupby(["X", "Y"]))
        mse_res.append(avg_mse_all)
        mae_res.append(avg_mae_all)
        print(f'Avg. Root Mean Squared Error:  {avg_mse_all}')
        print(f'Avg. Mean Absolute Error: {avg_mae_all}')
        
    results_df = pd.DataFrame({
        'PDE': [method for i in dev_permutations],
        'Obs_Dev': [dev[0] for dev in dev_permutations],
        'Mod_Dev': [dev[1] for dev in dev_permutations],
        'Lam_Res': lam_res,
        'Loss_Res': loss_res,
        'MSE_Res': mse_res,
        'MAE_Res': mae_res,
        'Ele_MSE_Res': avg_mse_per_ele,
        'Ele_MAE_Res': avg_mae_per_ele
        })

    return results_df