import os
import random as rn 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cmath

from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow import keras

from tensorflow.keras import regularizers
from tensorflow.keras import layers
from tensorflow.keras import utils
from tensorflow.keras.models import Model
from tensorflow.keras.constraints import MinMaxNorm

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

from itertools import product

import fmas
from fmas.tools import plot_evolution

pd.options.mode.chained_assignment = None

EPOCHS=600
BATCH=128

def build_1D_model(num_channels):  
    
    input = layers.Input(shape=(num_channels))
    
    x = layers.Dense(512, activation='tanh', dtype=tf.float64)(input)
    x = layers.Dense(512, activation='tanh', dtype=tf.float64)(x)
    x = layers.Dense(512, activation='tanh', dtype=tf.float64)(x)
    x = layers.Dense(512, activation='tanh', dtype=tf.float64)(x)
    x = layers.Dense(512, activation='tanh', dtype=tf.float64)(x)
    x = layers.Dense(num_channels, activation='linear', dtype=tf.float64)(x)

    model = Model(input, x)

    print(model.summary())
    
    return model

def custom_loss(y_true, y_pred, lam):
    
    mid=int(y_true.shape[1]/2)
    
    delta1 = keras.backend.abs(y_pred - y_true[:,:mid]) #obs
    delta2 = keras.backend.abs(y_pred - y_true[:,mid:]) #mod
    
    #loss for coupled features
    
    coupled_loss =  tf.math.reduce_mean(  ((lam) * delta1) **2
                                        + ((1-lam)   * delta2) **2)     
        
    out_loss = coupled_loss

    return out_loss

def plot_loss(mod_loss, lam_val):
    # Create figure and left axis
    fig, ax1 = plt.subplots()

    # Plot model loss on the left axis
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Model Loss', color='blue')
    ax1.plot(range(len(mod_loss)), mod_loss, color='blue', label='Model Loss')
    ax1.tick_params(axis='y', labelcolor='blue')

    # Create right axis
    ax2 = ax1.twinx()

    # Plot lam values on the right axis
    ax2.set_ylabel('Lam Values', color='red')
    ax2.plot(range(len(lam_val)), lam_val, color='red', label='Lam Values')
    ax2.tick_params(axis='y', labelcolor='red')

    # Show legend
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')

    # Show the plot
    plt.show()
    
def plot_multi_loss(mod_loss_lists, lam_val_lists):
    num_plots = len(mod_loss_lists)
    num_cols = num_plots  # Number of columns in the subplot grid
    num_rows = 1#-(-num_plots // num_cols)  # Ceiling division to calculate number of rows

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 5 * num_rows))

    for i, (mod_loss, lam_val) in enumerate(zip(mod_loss_lists, lam_val_lists)):
        row = i // num_cols
        col = i % num_cols
        ax = axes[row, col] if num_rows > 1 else axes[col]

        # Plot model loss on the left axis
        ax.plot(range(len(mod_loss)), mod_loss, color='blue', label='Model Loss')
        ax.set_xlabel('Training Iterations')
        ax.set_ylabel('Model Loss', color='blue')
        ax.tick_params(axis='y', labelcolor='blue')

        # Create right axis
        ax2 = ax.twinx()

        # Plot lam values on the right axis
        ax2.plot(range(len(lam_val)), lam_val, color='red', label='$\lambda$ Values')
        ax2.set_ylabel('Lam Values', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
   
        if i == num_plots - 1:
            ax.set_ylabel('')
            ax2.set_ylabel('Lam Values', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
        elif i == 0:
            ax.set_ylabel('Model Loss', color='blue')
            ax.tick_params(axis='y', labelcolor='blue')
            ax2.set_ylabel('')
        else:
            ax.set_ylabel('')
            ax2.set_ylabel('')
            

    # Adjust layout
    plt.tight_layout()

    # Show the plot
    plt.show()



def train_surrogate(df_X, df_Y, epochs=100, batch=64, x_features=['Obs_Time_R', 'Obs_Time_I'],
                    y_features = ['Obs_Time_R_Next',   'Obs_Time_I_Next','Model_Time_R_Next', 'Model_Time_I_Next'],
                    plot=True, random_seed=None, update_lambda=True):
    
    EPOCHS=epochs
    BATCH=batch
    
    if random_seed is not None:
        #Random Seeding
        os.environ['PYTHONHASHSEED'] = '0'
        np.random.seed(random_seed)
        rn.seed(random_seed)
        tf.compat.v2.random.set_seed(random_seed)
    
    # Custom training loop
    mod_loss=[]
    lam_vals=[]
    
    lam_val=0.5
    tune_lam = tf.Variable(lam_val, trainable=True, constraint=lambda t: tf.clip_by_value(t, 0, 1),dtype=np.float64)

    # Use a gradient-based optimizer
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=0.001)
    lam_optimizer = tf.keras.optimizers.RMSprop(learning_rate=0.001)
    
    df_x=df_X[x_features]
    # Find the overall min and max values for each column
    min_values_overall = np.min(df_x.apply(lambda col: col.explode()),axis=0)
    max_values_overall = np.max(df_x.apply(lambda col: col.explode()),axis=0)
    
    df_x = df_x.apply(lambda col: [(2 * (val - min_values_overall[col.name]) / 
                                (max_values_overall[col.name] - min_values_overall[col.name]) - 1) for val in col])

    feature_arrays = [np.array(df_x[feature].tolist()) for feature in x_features]
    x_train = np.column_stack(feature_arrays)
    
    df_y=df_Y[y_features]
    min_values_overall = np.min(df_y.apply(lambda col: col.explode()),axis=0)
    max_values_overall = np.max(df_y.apply(lambda col: col.explode()),axis=0)
    df_y = df_y.apply(lambda col: [(2 * (val - min_values_overall[col.name]) / 
                                (max_values_overall[col.name] - min_values_overall[col.name]) - 1) for val in col])
    
    feature_arrays = [np.array(df_y[feature].tolist()) for feature in y_features]
    y_train = np.column_stack(feature_arrays)    
    
    model = build_1D_model(num_channels=x_train.shape[1])
    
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

            print(f'''Batch={round(percent_complete,2)
                    }%; Loss={np.round(model_loss,5)}; Lambda={np.round(tune_lam.value(),5)} \t'''
                  , end='\r', flush=True)
            
            # Update the model weights
            gradients = tape.gradient(model_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            # Update the hyperparameter
            if(update_lambda):
                lam_gradients = tape.gradient(lam_loss, [tune_lam])
                lam_optimizer.apply_gradients(zip(lam_gradients, [tune_lam]))

        mod_loss.append(model_loss)
        lam_vals.append(tune_lam.value())
        print(f"Epoch: {epoch}; Train Loss: {model_loss};  Lambda Values: {tune_lam.value()}")
    
    if(plot):
        plot_loss(mod_loss, lam_vals)
    return model, mod_loss, lam_vals

def build_polar_dataset(og_df):
    df=og_df.copy()

    # Shift 'Y' to create a lagged version
    df['True_Time_R_Next'] =  df['True_Time_R'].shift(-1)
    df['True_Time_Theta_Next'] =  df['True_Time_Theta'].shift(-1)
    df['True_Freq_R_Next'] =  df['True_Freq_R'].shift(-1)
    df['True_Freq_Theta_Next'] =  df['True_Freq_Theta'].shift(-1)


    df['Model_Time_R_Next'] =  df['Model_Time_R'].shift(-1)
    df['Model_Time_Theta_Next'] =  df['Model_Time_Theta'].shift(-1)
    df['Model_Freq_R_Next'] =  df['Model_Freq_R'].shift(-1)
    df['Model_Freq_Theta_Next'] =  df['Model_Freq_Theta'].shift(-1)

    df['Obs_Time_R_Next'] =  df['Obs_Time_R'].shift(-1)
    df['Obs_Time_Theta_Next'] =  df['Obs_Time_Theta'].shift(-1)
    df['Obs_Freq_R_Next'] =  df['Obs_Freq_R'].shift(-1)
    df['Obs_Freq_Theta_Next'] =  df['Obs_Freq_Theta'].shift(-1)

    # Drop the last row since there is no corresponding 'Time' for the shifted 'Y'
    df = df.dropna()

    df_X = df[['Time', 'AngularFreq', 'PropDist', 
               'True_Time_R','True_Time_Theta','True_Freq_R','True_Freq_Theta',
               'Model_Time_R', 'Model_Time_Theta', 'Model_Freq_R', 'Model_Freq_Theta',
               'Obs_Time_R', 'Obs_Time_Theta', 'Obs_Freq_R', 'Obs_Freq_Theta']].copy()


    df_Y = df[['Time', 'AngularFreq', 'PropDist', 
               'True_Time_R_Next','True_Time_Theta_Next','True_Freq_R_Next','True_Freq_Theta_Next',
               'Model_Time_R_Next', 'Model_Time_Theta_Next', 'Model_Freq_R_Next', 'Model_Freq_Theta_Next',
               'Obs_Time_R_Next', 'Obs_Time_Theta_Next', 'Obs_Freq_R_Next', 'Obs_Freq_Theta_Next']].copy()
    
    return df_X, df_Y

def build_complex_dataset(og_df):
    df=og_df.copy()

    # Shift 'Y' to create a lagged version
    df['True_Time_R_Next'] =  df['True_Time_R'].shift(-1)
    df['True_Time_I_Next'] =  df['True_Time_I'].shift(-1)
    df['True_Freq_R_Next'] =  df['True_Freq_R'].shift(-1)
    df['True_Freq_I_Next'] =  df['True_Freq_I'].shift(-1)

    df['Model_Time_R_Next'] = df['Model_Time_R'].shift(-1)
    df['Model_Time_I_Next'] = df['Model_Time_I'].shift(-1)
    df['Model_Freq_R_Next'] = df['Model_Freq_R'].shift(-1)
    df['Model_Freq_I_Next'] = df['Model_Freq_I'].shift(-1)

    df['Obs_Time_R_Next'] =   df['Obs_Time_R'].shift(-1)
    df['Obs_Time_I_Next'] =   df['Obs_Time_I'].shift(-1)
    df['Obs_Freq_R_Next'] =   df['Obs_Freq_R'].shift(-1)
    df['Obs_Freq_I_Next'] =   df['Obs_Freq_I'].shift(-1)

    df['Unmodified_Complex_Vals_Next'] = df['Unmodified_Complex_Vals'].shift(-1)

    # Drop the last row since there is no corresponding 'Time' for the shifted 'Y'
    df = df.dropna()

    df_X = df[['Time', 'AngularFreq', 'PropDist', 
               'True_Time_R','True_Time_I','True_Freq_R','True_Freq_I',
               'Model_Time_R', 'Model_Time_I', 'Model_Freq_R', 'Model_Freq_I',
               'Obs_Time_R', 'Obs_Time_I', 'Obs_Freq_R', 'Obs_Freq_I', 'Unmodified_Complex_Vals', 'Mod_Noisy_Complex', 
               'Obs_Noisy_Complex']].copy()

    df_Y = df[['Time','AngularFreq', 'PropDist', 
               'True_Time_R_Next','True_Time_I_Next','True_Freq_R_Next','True_Freq_I_Next',
               'Model_Time_R_Next', 'Model_Time_I_Next', 'Model_Freq_R_Next', 'Model_Freq_I_Next',
               'Obs_Time_R_Next', 'Obs_Time_I_Next', 'Obs_Freq_R_Next', 'Obs_Freq_I_Next',
               'Unmodified_Complex_Vals_Next']].copy()


    return df_X, df_Y

def verify_results(df_X, df_Y, og_df, x_feats, y_feats, ft, model, take_difference, diff_feat=None, plot=True):
    mse_all=0
    mae_all=0

    all_preds=[]

    #if(take_difference):
        #all_preds.append(og_df['Unmodified_Complex_Vals'].loc[0])
    #    all_preds.append(np.vectorize(complex)(df_X['True_Time_R'].loc[0], df_X['True_Time_I'].loc[0]))
    
    df_x=df_X[x_feats]
    
    # Find the overall min and max values for each column_
    min_vals = np.min(df_x.apply(lambda col: col.explode()),axis=0)
    max_vals = np.max(df_x.apply(lambda col: col.explode()),axis=0)

    df_X[x_feats] = df_x.apply(lambda col: [(2 * (val - min_vals[col.name]) / 
                                               (max_vals[col.name] - min_vals[col.name]) - 1) for val in col])

    print(x_feats)
    
    i=0
    for t in (df_Y['Time']):

        #Collect testing signal over full prop distance
        x_test = df_X[(df_X['Time'] == (t))]
        feature_arrays = [np.array(x_test[feature].tolist()) for feature in x_feats]
        x_test = np.column_stack(feature_arrays) #flatten b/c 1 instance

        #Make the flat prediction of real and imaginary parts
        y_pred = model(x_test)

        #Prepare test data - convert from flat real and imaginary FT parts back to full complex numbers
        y_test = df_Y[(df_Y['Time'] == t)]
        feature_arrays = [np.array(y_test[feature].tolist()) for feature in y_feats]
        y_test = np.column_stack(feature_arrays) #flatten b/c 1 instance

        #Denormalize the result
        components = np.array(np.split(np.array(y_pred[0,:]), 2))
        components = components * 0.5 * (np.array(max_vals).reshape(2, 1) - np.array(min_vals).reshape(2, 1)) 
        + 0.5 * (np.array(max_vals).reshape(2, 1) + np.array(min_vals).reshape(2, 1))

        #Convert back to complex values for plotting
        time_components = np.vectorize(complex)(components[0, :], components[1, :])

        if(ft>0):
            time_components=np.fft.ifft(np.pad(time_components, (0,len(df_X['PropDist'][0])-ft),'constant'))        
        
        if(take_difference):
            time_components = time_components+np.array(df_X[diff_feat].loc[i])
        
        # Calculate MSE for real and imaginary parts separately
        #mse_real = np.mean(np.square(np.real(y_test) - np.real(time_components)))
        #mse_imag = np.mean(np.square(np.imag(y_test) - np.imag(time_components)))

        #mae_real = np.mean(np.abs(np.real(y_test) - np.real(time_components)))
        #mae_imag = np.mean(np.abs(np.imag(y_test) - np.imag(time_components)))

        # Combine MSE for real and imaginary parts
        #mse = (mse_real + mse_imag) / 2.0
        #mae = (mae_real + mae_imag) / 2.0

        mse = np.mean(np.square(np.abs(y_test - time_components)))
        mae = np.mean(np.abs(y_test - time_components)) 
        
        mse_all += mse 
        mae_all += mae
        
        i=i+1
        all_preds.append(time_components)    
    avg_mse = mse_all/len(df_Y["Time"])
    avg_mae = mae_all/len(df_Y["Time"])
    print(f'Avg. Mean Squared Error:  {avg_mse}')
    print(f'Avg. Mean Absolute Error: {avg_mae}')

    all_preds = np.array(all_preds)

    print(all_preds.shape)
    
    #if(take_difference):
    #    all_preds = all_preds+np.array(df_X['Unmodified_Complex_Vals'].values.tolist())
    #    print(all_preds.shape)
    
    if(plot):
        print('Predicted Result')
        plot_evolution( np.array(og_df['PropDist'])[0], np.array(og_df['Time']), all_preds.T,
                t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)  

        print('True Result')
        plot_evolution( np.array(og_df['PropDist'])[0], np.array(og_df['Time']), 
                       np.array(og_df['Unmodified_Complex_Vals'].tolist()).T,
                t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False) 
    
    return avg_mse, avg_mae