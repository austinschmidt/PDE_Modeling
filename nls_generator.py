import random
import sys
import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as col

import fmas
from fmas.models import ModelBaseClass
from fmas.config import FTFREQ, FT, IFT, C0
from fmas.solver import SySSM
from fmas.grid import Grid
from fmas.tools import plot_evolution

import cmath

class NSE(ModelBaseClass):
    def __init__(self, w, b2 = -1.0, gamma = 1.0):
        super().__init__(w, 0.5*b2*w*w)
        self.gamma = gamma

    @property
    def Lw(self):
        return 1j*self.beta_w

    def Nw(self, uw):
        ut = IFT(uw)
        return 1j*self.gamma*FT(np.abs(ut)**2*ut)

    def claw(self, i, zi, w, uw):
        return np.sum(np.abs(uw)**2)

def generate_output( t_max=30., t_num=2**12, z_num=1000,
                     obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
                     random_seed=None, save=False, file_name='nls_output.csv'):
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    # -- DEFINE SIMULATION PARAMETERS
    # ... WAVEGUIDE PROPERTIES
    b2 = -1.0
    gamma = 1.

    # ... TEST PULSE PROPERTIES
    t0 = 1.                       # soliton duration
    P0 = np.abs(b2)/t0/t0/gamma   # peak-intensity
    LD = t0*t0/np.abs(b2)         # dispersion length
    N_sol = 3                     # soliton order

    # ... COMPUTATIONAL DOMAIN
    t_max = t_max                  # max grid value
    t_num = t_num                 # number of grid points
    z_max  = 0.5*np.pi*LD         # propagation distance
    z_num  = z_num                 # number of solution steps
    z_skip = 2                    # tune temporal resolution


    #... NO NOISE TRUE MODEL
    print("Generating NLS From Perfect Initial Conditions...")
    print("\n")
    grid = Grid( t_max = t_max, t_num = t_num, z_max = z_max, z_num = z_num)
    model = NSE(grid.w, b2, gamma)
    solver1 = SySSM(model.Lw, model.Nw)

    u_0t = N_sol*np.sqrt(P0)/np.cosh(grid.t/t0)
    solver1.set_initial_condition(grid.w, FT(u_0t))

    solver1.propagate(z_range = z_max, n_steps = z_num, n_skip = z_skip)
    plot_evolution( solver1.z, grid.t, solver1.utz,
        t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)


    #... NOISY INITIAL CONDITIONS MODEL
    print("Generating NLS From Noisy Initial Conditions...")
    grid = Grid( t_max = t_max, t_num = t_num, z_max = z_max, z_num = z_num)
    model = NSE(grid.w, b2, gamma)
    solver2 = SySSM(model.Lw, model.Nw)

    u_0t = N_sol*np.sqrt(P0)/np.cosh(grid.t/t0) + np.random.normal(0, 0.1, grid.t.shape)
    solver2.set_initial_condition(grid.w, FT(u_0t))

    solver2.propagate(z_range = z_max, n_steps = z_num, n_skip = z_skip)
    plot_evolution( solver2.z, grid.t, solver2.utz,
        t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)


    #... NOISY OBSERVED CONDITIONS
    print("Generating NLS From Perfect Initial Conditions With Noise Added At Observation...")
    grid = Grid( t_max = t_max, t_num = t_num, z_max = z_max, z_num = z_num)
    model = NSE(grid.w, b2, gamma)
    solver3 = SySSM(model.Lw, model.Nw)

    u_0t = N_sol*np.sqrt(P0)/np.cosh(grid.t/t0)
    solver3.set_initial_condition(grid.w, FT(u_0t))

    solver3.propagate(z_range = z_max, n_steps = z_num, n_skip = z_skip)
    plot_evolution( solver3.z, grid.t, solver3.utz + np.random.normal(0, 0.1, grid.t.shape),
        t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)
    
    
    #... GENERATE OUTPUT DATA
    results_df = pd.DataFrame(columns=['Time', 'AngularFreq', 'PropDist', 
                                   'True_Time_R',  'True_Time_Theta',  'True_Freq_R',  'True_Freq_Theta',
                                   'Model_Time_R', 'Model_Time_Theta', 'Model_Freq_R', 'Model_Freq_Theta',
                                   'Obs_Time_R',   'Obs_Time_Theta',   'Obs_Freq_R',   'Obs_Freq_Theta'])
    
    # Append the results to the DataFrame one row at a time
    for i in range(len(grid.t)):

        #Metadata 
        time_instance = grid.t[i]
        angular_velocity_instance = grid.w[i]
        propagation_distance = solver1.z

        #Ground truth - no noise
        true_utz_instance = np.array(list(map(lambda z: cmath.polar(z), solver1.utz[:, i])))
        true_uwz_instance = np.array(list(map(lambda z: cmath.polar(z), solver1.uwz[:, i])))

        #Noise added to initial condition
        model_utz_instance = np.array(list(map(lambda z: cmath.polar(z), solver2.utz[:, i])))
        model_uwz_instance = np.array(list(map(lambda z: cmath.polar(z), solver2.uwz[:, i])))

        #Noise added to each wave when 'observed'
        obs_utz_instance = np.array(list(map(lambda z: cmath.polar(z), 
                                             solver3.utz[:, i] + np.random.normal(0, 0.1, solver3.z.shape))))

        obs_uwz_instance = np.array(list(map(lambda z: cmath.polar(z), 
                                             solver3.uwz[:, i] + np.random.normal(0, 0.1, solver3.z.shape))))

        results_df.loc[i] = [time_instance, angular_velocity_instance, propagation_distance, 
                             true_utz_instance[:,0], true_utz_instance[:,1], true_uwz_instance[:,0], true_uwz_instance[:,1],
                             model_utz_instance[:,0], model_utz_instance[:,1], model_uwz_instance[:,0], model_uwz_instance[:,1],
                             obs_utz_instance[:,0], obs_utz_instance[:,1], obs_uwz_instance[:,0], obs_uwz_instance[:,1]]
    return results_df


def generate_complex_output( t_max=30., t_num=2**12, z_num=1000, ft=-1,
                     obs_mean=0, obs_std_dev=0.1, model_mean=0, model_std_dev=0.1, 
                     take_difference=False, random_seed=None, save=False, file_name='nls_output.csv'):
    
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    # -- DEFINE SIMULATION PARAMETERS
    # ... WAVEGUIDE PROPERTIES
    b2 = -1.0
    gamma = 1.

    # ... TEST PULSE PROPERTIES
    t0 = 1.                       # soliton duration
    P0 = np.abs(b2)/t0/t0/gamma   # peak-intensity
    LD = t0*t0/np.abs(b2)         # dispersion length
    N_sol = 3                     # soliton order
    
    # ... COMPUTATIONAL DOMAIN
    t_max = t_max                  # max grid value
    t_num = t_num                 # number of grid points
    z_max  = 0.5*np.pi*LD         # propagation distance
    z_num  = z_num                 # number of solution steps
    z_skip = 2                    # tune temporal resolution


    #... NO NOISE TRUE MODEL
    print("Generating NLS From Perfect Initial Conditions...")
    print("\n")
    grid = Grid( t_max = t_max, t_num = t_num, z_max = z_max, z_num = z_num)
    model = NSE(grid.w, b2, gamma)
    solver1 = SySSM(model.Lw, model.Nw)

    u_0t = N_sol*np.sqrt(P0)/np.cosh(grid.t/t0)
    solver1.set_initial_condition(grid.w, FT(u_0t))

    solver1.propagate(z_range = z_max, n_steps = z_num, n_skip = z_skip)
  
    if(take_difference):
        #Stack the original value in first seat
        solver1_utz = np.vstack((solver1.utz[0], np.diff(solver1.utz, axis=0)))
        solver1_uwz = np.vstack((solver1.uwz[0], np.diff(solver1.uwz, axis=0)))
    else:
        solver1_utz = solver1.utz
        solver1_uwz = solver1.uwz
        
    plot_evolution( solver1.z, grid.t, solver1.utz,
        t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)        

    #... NOISY INITIAL CONDITIONS MODEL
    print("Generating NLS From Noisy Initial Conditions...")
    grid = Grid( t_max = t_max, t_num = t_num, z_max = z_max, z_num = z_num)
    model = NSE(grid.w, b2, gamma)
    solver2 = SySSM(model.Lw, model.Nw)

    u_0t = N_sol*np.sqrt(P0)/np.cosh(grid.t/t0) + np.random.normal(model_mean, model_std_dev, grid.t.shape)
    solver2.set_initial_condition(grid.w, FT(u_0t))

    solver2.propagate(z_range = z_max, n_steps = z_num, n_skip = z_skip)
    
    if(take_difference):
        #Stack the original value in first seat
        solver2_utz = np.vstack((solver2.utz[0], np.diff(solver2.utz, axis=0)))
        solver2_uwz = np.vstack((solver2.uwz[0], np.diff(solver2.uwz, axis=0)))
        non_diff_solver2_utz = solver2.utz
    else:
        non_diff_solver2_utz = solver2.utz
        solver2_utz = solver2.utz
        solver2_uwz = solver2.uwz    
    
    plot_evolution( solver2.z, grid.t, non_diff_solver2_utz,
        t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)
    
    
    #... NOISY OBSERVED CONDITIONS
    print("Generating NLS From Perfect Initial Conditions With Noise Added At Observation...")
    grid = Grid( t_max = t_max, t_num = t_num, z_max = z_max, z_num = z_num)
    model = NSE(grid.w, b2, gamma)
    solver3 = SySSM(model.Lw, model.Nw)

    u_0t = N_sol*np.sqrt(P0)/np.cosh(grid.t/t0)
    solver3.set_initial_condition(grid.w, FT(u_0t))

    solver3.propagate(z_range = z_max, n_steps = z_num, n_skip = z_skip)
    
    if(take_difference):
        #Stack the original value in first seat
        solver3_utz = np.vstack((solver3.utz[0], np.diff(solver3.utz + np.random.normal(obs_mean, obs_std_dev, solver3.utz.shape), axis=0)))
        solver3_uwz = np.vstack((solver3.uwz[0], np.diff(solver3.uwz + np.random.normal(obs_mean, obs_std_dev, solver3.uwz.shape), axis=0)))
        non_diff_solver3_utz = solver3.utz + np.random.normal(obs_mean, obs_std_dev, solver3.utz.shape)
    else:
        solver3_utz = solver3.utz + np.random.normal(obs_mean, obs_std_dev, solver3.utz.shape)
        solver3_uwz = solver3.uwz + np.random.normal(obs_mean, obs_std_dev, solver3.uwz.shape)
        non_diff_solver3_utz = solver3.utz + np.random.normal(obs_mean, obs_std_dev, solver3.utz.shape)
        
    plot_evolution( solver3.z, grid.t, non_diff_solver3_utz,
        t_lim = (-4,4), w_lim = (-50,50), DO_T_LOG=False)
    
    #... GENERATE OUTPUT DATA
    results_df = pd.DataFrame(columns=['Time', 'AngularFreq', 'PropDist', 
                                       'True_Time_R',  'True_Time_I',  'True_Freq_R',  'True_Freq_I',
                                       'Model_Time_R', 'Model_Time_I', 'Model_Freq_R', 'Model_Freq_I',
                                       'Obs_Time_R',   'Obs_Time_I',   'Obs_Freq_R',   'Obs_Freq_I',
                                       'Unmodified_Complex_Vals', 'Mod_Noisy_Complex', 'Obs_Noisy_Complex'])
        
    # Append the results to the DataFrame one row at a time
    for i in range(len(grid.t)):
        #Metadata 
        time_instance = grid.t[i]
        angular_velocity_instance = grid.w[i]
        propagation_distance = solver1.z
        unmod_complex_vals=solver1.utz[:,i]
        mod_noisy_complex=non_diff_solver2_utz[:,i]
        obs_noisy_complex=non_diff_solver3_utz[:,i]
        
        if(ft<=0):
            #Ground truth - no noise
            true_utz_instance_r = [z.real for z in solver1_utz[:,i]]
            true_utz_instance_i = [z.imag for z in solver1_utz[:,i]]

            true_uwz_instance_r = [z.real for z in solver1_uwz[:,i]]
            true_uwz_instance_i = [z.imag for z in solver1_uwz[:,i]]

            #Noise added to initial condition
            model_utz_instance_r = [z.real for z in solver2_utz[:,i]]
            model_utz_instance_i = [z.imag for z in solver2_utz[:,i]]

            model_uwz_instance_r = [z.real for z in solver2_uwz[:,i]]
            model_uwz_instance_i = [z.imag for z in solver2_uwz[:,i]]

            #Noise added to each wave when 'observed'
            obs_utz_instance_r = [z.real for z in solver3_utz[:,i]]
            obs_utz_instance_i = [z.imag for z in solver3_utz[:,i]]

            obs_uwz_instance_r = [z.real for z in solver3_uwz[:,i]]
            obs_uwz_instance_i = [z.imag for z in solver3_uwz[:,i]]

        else:

            # Compute the Fourier transform keeping only the first ft components
            #Time Domain
            ft_utz1 = np.fft.fft(solver1_utz[:,i])
            ftt_utz1 = ft_utz1[:ft]           
            
            ft_utz2 = np.fft.fft(solver2_utz[:,i])
            ftt_utz2 = ft_utz2[:ft]
            
            ft_utz3 = np.fft.fft(solver3_utz[:,i])
            ftt_utz3 = ft_utz3[:ft]
            
            #Frequency Domain
            ft_uwz1 = np.fft.fft(solver1_uwz[:,i])
            ftt_uwz1 = ft_uwz1[:ft]
            
            ft_uwz2 = np.fft.fft(solver2_uwz[:,i])
            ftt_uwz2 = ft_uwz2[:ft]
            
            ft_uwz3 = np.fft.fft(solver3_uwz[:,i])
            ftt_uwz3 = ft_uwz3[:ft]
            
            #Ground truth - no noise
            true_utz_instance_r = [z.real for z in ftt_utz1]
            true_utz_instance_i = [z.imag for z in ftt_utz1]

            true_uwz_instance_r = [z.real for z in ftt_uwz1]
            true_uwz_instance_i = [z.imag for z in ftt_uwz1]

            #Noise added to initial condition
            model_utz_instance_r = [z.real for z in ftt_utz2]
            model_utz_instance_i = [z.imag for z in ftt_utz2]

            model_uwz_instance_r = [z.real for z in ftt_uwz2]
            model_uwz_instance_i = [z.imag for z in ftt_uwz2]

            #Noise added to each wave when 'observed'
            obs_utz_instance_r = [z.real for z in ftt_utz3]
            obs_utz_instance_i = [z.imag for z in ftt_utz3]

            obs_uwz_instance_r = [z.real for z in ftt_uwz3]
            obs_uwz_instance_i = [z.imag for z in ftt_uwz3]            
            
        results_df.loc[i] = [time_instance, angular_velocity_instance, propagation_distance, 
                             true_utz_instance_r, true_utz_instance_i, true_uwz_instance_r, true_uwz_instance_i,
                             model_utz_instance_r, model_utz_instance_i, model_uwz_instance_r, model_uwz_instance_i,
                             obs_utz_instance_r, obs_utz_instance_i, obs_uwz_instance_r, obs_uwz_instance_i,
                             unmod_complex_vals, mod_noisy_complex, obs_noisy_complex]
    return results_df


