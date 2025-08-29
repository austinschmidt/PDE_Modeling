import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

from pde import ScalarField, UnitGrid, DataTracker

from pde import DiffusionPDE, KPZInterfacePDE, KuramotoSivashinskyPDE, CahnHilliardPDE, SwiftHohenbergPDE

def simple_diffusion(diffusivity=0.1, grid_size=[64,64], initial_min=0.0, initial_max=1.0, t_range=100, dt=0.001, 
                     random_seed=None, num_observations=10, obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
                     save=False, file_name='pde_output.csv'): 

    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        rng = np.random.default_rng(random_seed)
    else:
        rng=None
        
    grid = UnitGrid(grid_size)  # generate grid
    state = ScalarField.random_uniform(grid, initial_min, initial_max, rng=rng)  # generate initial condition

    eq = DiffusionPDE(diffusivity=diffusivity)  # define the pde
    
    data_tracker = DataTracker(get_data, interval=1)

    result = eq.solve(state, t_range=t_range, tracker=[data_tracker], dt=dt)

    output_df = generate_output(data_tracker, num_observations, 
                                obs_mean, obs_std_dev, model_mean, model_std_dev, 
                                save, file_name)
        
    return output_df

#Kardar–Parisi–Zhang (KPZ) equation
def simple_kpz(nu=0.5, lmbda=1.0, grid_size=[64,64], initial_min=0.0, initial_max=1.0, t_range=100, dt=0.001, 
               random_seed=None, num_observations=10, obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
               save=False, file_name='pde_output.csv'):
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        rng = np.random.default_rng(random_seed)
    else:
        rng=None
        
    grid = UnitGrid(grid_size)  # generate grid
    state = ScalarField.random_uniform(grid, initial_min, initial_max, rng=rng)  # generate initial condition

    eq = KPZInterfacePDE(nu=nu, lmbda=lmbda)  # define the pde

    data_tracker = DataTracker(get_data, interval=1)

    result = eq.solve(state, t_range=t_range, tracker=[data_tracker])
    
    output_df = generate_output(data_tracker, num_observations, 
                                obs_mean, obs_std_dev, model_mean, model_std_dev, 
                                save, file_name)
        
    return output_df

#Kuramoto–Sivashinsky equation
def simple_ks(nu=1.0, grid_size=[64,64], initial_min=0.0, initial_max=1.0, t_range=100, dt=0.001,
              random_seed=None, num_observations=10, obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
              save=False, file_name='pde_output.csv'):   
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        rng = np.random.default_rng(random_seed)
    else:
        rng=None
        
    grid = UnitGrid(grid_size)  # generate grid
    state = ScalarField.random_uniform(grid, initial_min, initial_max, rng=rng)  # generate initial condition

    eq = KuramotoSivashinskyPDE(nu=nu)  # define the pde

    data_tracker = DataTracker(get_data, interval=1)

    result = eq.solve(state, t_range=t_range, tracker=[data_tracker])
    
    output_df = generate_output(data_tracker, num_observations, 
                                obs_mean, obs_std_dev, model_mean, model_std_dev, 
                                save, file_name)
        
    return output_df

#Cahn-Hilliard equation
def simple_ch(interface_width=1, grid_size=[64,64], initial_min=0.0, initial_max=1.0, t_range=100, dt=0.001, 
              random_seed=None, num_observations=10, obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
              save=False, file_name='pde_output.csv'):   
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        rng = np.random.default_rng(random_seed)
    else:
        rng=None
        
    grid = UnitGrid(grid_size)  # generate grid
    state = ScalarField.random_uniform(grid, initial_min, initial_max, rng=rng)  # generate initial condition

    eq = CahnHilliardPDE(interface_width=interface_width)  # define the pde

    data_tracker = DataTracker(get_data, interval=1)

    result = eq.solve(state, t_range=t_range, tracker=[data_tracker])
    
    output_df = generate_output(data_tracker, num_observations, 
                                obs_mean, obs_std_dev, model_mean, model_std_dev, 
                                save, file_name)
        
    return output_df

#Swift-Hohenberg equation
def simple_sh(rate=0.1, kc2=1.0, delta=1.0, grid_size=[64,64], initial_min=0.0, initial_max=1.0, t_range=100, dt=0.001, 
              random_seed=None, num_observations=10, obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
              save=False, file_name='pde_output.csv'):   
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        rng = np.random.default_rng(random_seed)
    else:
        rng=None
        
    grid = UnitGrid(grid_size)  # generate grid
    state = ScalarField.random_uniform(grid, initial_min, initial_max, rng=rng)  # generate initial condition

    eq = SwiftHohenbergPDE(rate=rate, kc2=kc2, delta=delta)  # define the pde

    data_tracker = DataTracker(get_data, interval=1)

    result = eq.solve(state, t_range=t_range, tracker=[data_tracker])  
    
    output_df = generate_output(data_tracker, num_observations, 
                                obs_mean, obs_std_dev, model_mean, model_std_dev, 
                                save, file_name)
        
    return output_df

def get_data(state, time):
        data_copy = state.data.copy()
        return {"data": data_copy}
    
def generate_output(data_tracker, num_observations=10, obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
                    save=False, file_name='pde_output.csv'):
    
    random.seed(42)
    np.random.seed(42)
    
    results_df = pd.DataFrame(columns=['Time', 'X', 'Y', 'Value'])
    dfs = []
    
    # Generate random indices within the grid size
    random_indices = np.random.randint(0, data_tracker.dataframe['data'][0].shape[0], size=(num_observations, 2))
    
    # Plot each data array in the dataframe
    for i, array in enumerate(data_tracker.dataframe['data']):
        # Append the results to the DataFrame
        df = pd.DataFrame({
            'Time': i,
            'X': random_indices[:, 0],
            'Y': random_indices[:, 1],
            'Value': array[random_indices[:, 0], random_indices[:, 1]]
        })

        dfs.append(df)
        
        results_df = pd.concat(dfs, ignore_index=True)
        
    data_grid = data_tracker.dataframe['data']
    
    # Parameters for MODELED Gaussian noise
    noisy_grid = data_tracker.dataframe['data']

    for i, array in enumerate(data_tracker.dataframe['data']):
        noisy_grid[i] = data_grid[i] + np.random.normal(model_mean, model_std_dev, data_grid[0].shape)
        
    # Parameters for OBSERVED Gaussian noise
    noisy_observations = results_df.copy()
    noisy_observations['Value'] = results_df['Value'] + np.random.normal(obs_mean, obs_std_dev, len(results_df['Value']))
    
    output_df = pd.DataFrame(columns=['Time', 'X', 'Y', 'True', 'Observation', 'Model'])
    
    dfs = []
    # Plot each data array in the dataframe
    for i, array in enumerate(data_grid):

        # Get the value at the random index
        observation = noisy_observations[(noisy_observations['Time'] == i)]

        # Append the results to the DataFrame
        df = pd.DataFrame({
            'Time': i,
            'X': random_indices[:, 0],
            'Y': random_indices[:, 1],
            'True': array[random_indices[:, 0], random_indices[:, 1]],
            'Observation': observation['Value'],
            'Model': noisy_grid[i][random_indices[:, 0], random_indices[:, 1]]
        })

        dfs.append(df)

        output_df = pd.concat(dfs, ignore_index=True)
        
    if(save==True):
        output_df.to_csv(file_name, index=False)
        
    return output_df
    
    
    
    
    
    
    
    
    
    