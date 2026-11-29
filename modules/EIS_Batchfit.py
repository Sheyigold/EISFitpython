"""
This module provides functions for batch analysis of EIS (Electrochemical Impedance Spectroscopy) data.

Key functionality includes:
- Batch fitting of EIS data with equivalent circuit models (Batch_fit)
- Stacked Nyquist plot for multiple datasets (Nyq_stack_plot)
- Arrhenius analysis and conductivity calculations (plot_arrhenius)
- Calculation of effective capacitance from constant phase elements (C_eff)
- Bootstrap refits of a batch fit (Batch_bootstrap)


Author: Sheyi Clement Adediwura 

'Please cite the following paper if you use this code:
S. C. Adediwura, N. Mathew, J. Schmedt auf der Günne, J. Mater. Chem. A 12 (2024) 15847–15857.
https://doi.org/10.1039/d3ta06237f

"""

#External libraries
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
from io import StringIO



#Custom libraries 
from EISFitpython import EISFit_main as fit 
from EISFitpython import data_extraction as dt 
from EISFitpython import circuit_main as Eqc



def Batch_fit(files, params, circuit, Temp, UB, LB, weight_mtd, method, single_chi='No', min_value=None, max_value=None, return_cov=False):
    """
    Perform batch fitting of EIS data for multiple files with equivalent circuit models.

    Returns the fitted parameters and their standard errors, one row per file.
    With return_cov=True the covariance matrix of every fit is returned as a
    third array of shape (number of files, number of parameters, number of parameters).
    """

    # Initialize main report storage
    full_report = StringIO()
    try:
        # Initialize storage lists
        results = []
        all_params = []
        all_fit_perror = []
        all_fit_pcov = []
        all_freq = []
        all_Z = []
        all_Z_fit = []
        
        T = Temp
        labels = [f"Data_{i+273}K" for i in T]
            
        # Print and store batch analysis header
        header = "\n\n" + " BATCH EIS ANALYSIS REPORT ".center(70) + "\n"
        header += "═" * 70 + f"\n\nCircuit Model: {circuit}\n" + "=" * 72 + "\n"
        sys.stdout.write(header)
        sys.stdout.flush()
        full_report.write(header)
        
        for filename, label in zip(files, labels):
            # Print and store individual analysis header
            analysis_header = f"\n{label.center(70)}\n{'='*70}\n"
            print(analysis_header, end='')  # Print to screen
            full_report.write(analysis_header)  # Store in report
            
            # Read data file
            file_extension = os.path.splitext(filename)[1].lower()
            if file_extension == '.txt':
                try:
                    data = dt.readNEISYS(filename)
                except:
                    data = dt.readTXT(filename)
            elif file_extension == '.csv':
                data = dt.readCSV(filename)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")
            
            # Trim data if needed
            if min_value is not None and max_value is not None:
                f, Z = dt.trim_data(data[0], data[1], fmin=min_value, fmax=max_value)
            else:
                f, Z = data
            
            # Perform fitting and capture output
            fit_output = StringIO()
            original_stdout = sys.stdout
            sys.stdout = fit_output
            params, fit_perror, fit_pcov = fit.fit_report(f, Z, params, circuit, UB, LB, weight_mtd, method, single_chi, return_cov=True)
            sys.stdout = original_stdout
            
            # Get fit results and display/store them
            fit_results = fit_output.getvalue()
            fit_output.close()
            print(fit_results, end='')  # Print to screen
            full_report.write(fit_results)  # Store in report
            
            # Calculate fitted impedance
            Z_function = Eqc.Z_curve_fit(circuit)
            Z_values = Z_function(f, *params)
            real_values = Z_values[:len(Z_values)//2]
            imag_values = Z_values[len(Z_values)//2:]
            Z_fit = real_values + 1j * imag_values
            
            # Save individual fit data
            fit_data_file = f'EIS_fit_{label}.txt'
            with open(fit_data_file, 'w') as file:
                # Write header information
                file.write(f"# Fitted impedance data for {label}\n")
                file.write(f"# Temperature: {T[files.index(filename)]}°C\n")
                file.write(f"# Frequency Range: {min(f):.2e} - {max(f):.2e} Hz\n")
                file.write(f"# Circuit Model: {circuit}\n")
                file.write(f"# Freq.[Hz]\t\tZs'[ohm]\t\tZs''[ohm]\n")  # Column headers

                # Sort data from high to low frequency
                sorted_indices = np.argsort(f)[::-1]  # Sort in descending order
                f_sorted = f[sorted_indices]
                Z_fit_sorted = Z_fit[sorted_indices]
                
                # Write experimental and fitted data from high to low frequency                    
                for freq, z_val in zip(f_sorted, Z_fit_sorted):
                    file.write(f"{freq:.6e}\t{z_val.real:.6e}\t{z_val.imag:.6e}\n")
            
            # Store results
            results.append((params, fit_perror))
            all_params.append(params)
            all_fit_perror.append(fit_perror)
            all_fit_pcov.append(fit_pcov)
            all_freq.append(f)
            all_Z.append(Z)
            all_Z_fit.append(Z_fit)
            
            # Create and save Nyquist plot
            figN, ax = plt.subplots(figsize=(5, 5), facecolor='w', edgecolor='b')
            params_dict = {'marker': 'o', 'color': 'k', 'ms': 6, 'ls': '', 'label': label, 'mfc': 'grey'}
            fit.nyquistPlot(ax, Z, params_dict)
            params_dict = {'marker': '*', 'color': 'darkred', 'ms': 6, 'lw': 2.5, 'ls': '', 'label': 'Fit', 'mfc': 'none'}
            fit.nyquistPlot(ax, Z_fit, params_dict)
            ax.legend(prop={'size': 6})
            
            # Save plot in current directory
            cwd = os.getcwd()
            figname = os.path.join(cwd, f"{label}-Nyquist_plot.svg")
            figN.savefig(figname, bbox_inches='tight')
            print(f"\nNyquist plot saved to: {os.path.abspath(figname)}")
            plt.show()
            plt.close(figN)
            
        # Create and save Bode plot
        figB, ax = plt.subplots(nrows=2, figsize=(5, 6))
        figB.subplots_adjust(hspace=0.12)
        
        markers = ["o","h","s","p","d","v","^","<",">","x","1","2","3","4","8","H","D","P","X","|","_",0,1,2,3,4,5,6,7,8,9,10,11]
        
        for freq, Z, Z_fit, marker, label in zip(all_freq, all_Z, all_Z_fit, markers, labels):
            params_dict = {'marker': marker, 'color': 'k', 'ms': 6, 'ls': '', 'label': label, 'mfc': 'grey'}
            fit.bodePlot(ax, freq, Z, params_dict, all_Z)
            params_dict = {'marker': '*', 'color': 'brown', 'ms': 6, 'ls': '', 'mfc': 'none'}
            fit.bodePlot(ax, freq, Z_fit, params_dict, all_Z)
        
        ax[0].legend(prop={'size': 7.5})
        ax[1].legend(prop={'size': 7})
        
        # Save Bode plot
        bode_filename = os.path.join(cwd, 'stack-bode_plot.svg')
        plt.savefig(bode_filename, bbox_inches='tight', dpi=300)
        print(f"\nBode plot saved to: {os.path.abspath(bode_filename)}")
        plt.show()
        plt.close(figB)
        
    finally:
        #print("[DEBUG] Entering finally block")
        #print(f"[DEBUG] Current stdout in finally: {sys.stdout}")
        
        # Get full report content
        full_report.write("\n\nAnalysis Complete\n")
        report_content = full_report.getvalue()
        full_report.close()
        
        # Save complete report
        report_file = f'Batch_EISfit_Report.txt'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
            
        print(f"\nComplete batch analysis results have been saved to: {os.path.abspath(report_file)}")

    if return_cov:
        return np.array(all_params), np.array(all_fit_perror), np.array(all_fit_pcov)
    return np.array(all_params), np.array(all_fit_perror)


def Batch_bootstrap(files, fit_params, circuit, UB, LB, weight_mtd, method, n_boot=1000, seed=0,
                    noise='gaussian', min_value=None, max_value=None):
    """
    Bootstrap refits for every file of a batch fit.

    Calls EISFit_main.bootstrap_fit for each spectrum with the parameters that
    Batch_fit returned for it. Use the same circuit, bounds, weighting, method
    and frequency limits as in the Batch_fit call.

    Parameters:
    -----------
    files : list
        Data files, in the same order as in Batch_fit
    fit_params : array, shape (number of files, number of parameters)
        Fitted parameters returned by Batch_fit
    circuit, UB, LB, weight_mtd, method, min_value, max_value :
        Same meaning as in Batch_fit
    n_boot : int, optional
        Number of refits per spectrum (default: 1000)
    seed : int, optional
        Seed of the random number generator; spectrum i uses seed + i
    noise : str, optional
        'gaussian' (default) or 'residual', see EISFit_main.bootstrap_fit

    Returns:
    --------
    samples : array, shape (n_boot, number of files, number of parameters)
        Refitted parameters. samples[:, i, j] is the distribution of
        parameter j for file i.
    """
    fit_params = np.atleast_2d(fit_params)
    if len(files) != len(fit_params):
        raise ValueError('fit_params must have one row per file')

    samples = []
    for i, filename in enumerate(files):
        file_extension = os.path.splitext(filename)[1].lower()
        if file_extension == '.txt':
            try:
                data = dt.readNEISYS(filename)
            except Exception:
                data = dt.readTXT(filename)
        elif file_extension == '.csv':
            data = dt.readCSV(filename)
        else:
            raise ValueError(f"Unsupported file extension: {file_extension}")

        if min_value is not None and max_value is not None:
            f, Z = dt.trim_data(data[0], data[1], fmin=min_value, fmax=max_value)
        else:
            f, Z = data

        samples.append(fit.bootstrap_fit(f, Z, fit_params[i], circuit, UB, LB,
                                         weight_mtd=weight_mtd, method=method,
                                         n_boot=n_boot, seed=seed + i, noise=noise))

    return np.stack(samples, axis=1)

def Nyq_stack_plot(files, Temp):
    """Creates a stacked Nyquist plot of multiple impedance spectra.

    Temp holds the temperatures in Celsius; the legend shows them in Kelvin.
    """
    
    # Create plot
    figN, ax = plt.subplots(figsize=(5, 5), facecolor='w', edgecolor='b')
    
    # Track maximum impedance for consistent scaling
    max_z = 0
    all_impedances = []
    
    
    # First pass: collect all impedance data and find maximum
    for filename in files:
        try:
            file_extension = os.path.splitext(filename)[1].lower()
            if file_extension == '.txt':
                try:
                    _, impedance = dt.readNEISYS(filename)
                except:
                    _, impedance = dt.readTXT(filename)
            elif file_extension == '.csv':
                _, impedance = dt.readCSV(filename)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")
                
            all_impedances.append(impedance)
            max_z = max(max_z, np.max(np.abs(impedance)))
        except Exception as e:
            print(f"Error reading file {filename}: {str(e)}")
            continue
    
    # Determine global scale and unit
    if max_z >= 1e9:
        scale = 1e9
        unit_label = r'\mathrm{G\Omega}'
    elif max_z >= 1e6:
        scale = 1e6
        unit_label = r'\mathrm{M\Omega}'
    elif max_z >= 1e3:
        scale = 1e3
        unit_label = r'\mathrm{k\Omega}'
    else:
        scale = 1
        unit_label = r'\mathrm{\Omega}'
    
    # Plot markers
    markers = ["o","*","h","s","p","d","v","^","<",">","x","1","2","3","4","8","H","D","P","X","|","_",0,1,2,3,4,5,6,7,8,9,10,11]

    
    # Second pass: plot with consistent scaling
    for i, (impedance, temp) in enumerate(zip(all_impedances, Temp)):
        # Scale impedance
        Z_scaled = impedance / scale
        
        # Plot parameters
        params_dict = {
            'marker': markers[i % len(markers)],
            'color': 'k',
            'ms': 5,
            'ls': '',
            'label': f'{temp+273}K',  # Temp is in Celsius, as in Batch_fit
            'mfc': 'none'
        }
        
        # Plot data
        ax.plot(Z_scaled.real, -Z_scaled.imag, **params_dict)
    
    # Configure plot
    ax.set_xlabel(r'$ \mathit{Z^{\prime}} \,/\, ' + unit_label + r'$', fontsize=15)
    ax.set_ylabel(r'$ \mathit{-Z^{\prime\prime}} \,/\, ' + unit_label + r'$', fontsize=15)
    ax.set_aspect('equal')
    
    # Calculate plot limits using scaled data
    x_max = max(np.max(imp.real / scale) for imp in all_impedances)
    y_max = max(np.max(-imp.imag / scale) for imp in all_impedances)
    
    # Add margins
    margin = 0.1
    ax.set_xlim([0, x_max * (1 + margin)])
    ax.set_ylim([0, y_max * (1 + margin)])
    
    # Format ticks and legend
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.legend(prop={'size': 6})
      # Save plot in current directory
    plot_path = os.path.join(os.getcwd(), 'Nyq_stackplot.svg')
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    
    print(f"\nNyquist stack plot saved to: {os.path.abspath(plot_path)}")
    
    plt.show()
    return ax


def plot_arrhenius(R_values, R_err=None, temp=None, diameter=None, thickness=None, labels=None):
    """
    Create Arrhenius plots and analyze conductivity with error propagation.
    
    Parameters:
    -----------
    R_values : list or array
        Resistance values in ohms
    R_err : list or array, optional
        Resistance error values
    temp : array
        Temperature values in Celsius
    diameter : float
        Sample diameter in cm
    thickness : float
        Sample thickness in cm
    labels : list, optional
        Labels for different components
    """
    output = StringIO()
    old_stdout = sys.stdout
    sys.stdout = output
    
    try:
        # Create figure
        fig, ax = plt.subplots(figsize=(5, 5), dpi=150, facecolor='w', edgecolor='k')
        
        # Handle single value inputs
        if not isinstance(R_values, list):
            R_values = [R_values]
            R_err = [R_err] if R_err is not None else [None]
            labels = [labels] if labels else ['--']
        
        # Set default labels
        if not labels:
            labels = [f'Component {i+1}' for i in range(len(R_values))]
        
        # Setup markers
        default_markers = ['o', 'h', 's', '^', 'v', '<', '>', 'p', '*']
        markers = default_markers[:len(R_values)]
        
        # Calculate sample area and measurement errors
        A = np.pi * (diameter/2)**2
        l_err = 0.001  # Length measurement error in cm
        A_err = 0.01   # Area measurement error in cm^2
        T_kelvin = temp + 273.15

        # Initialize storage
        conductivities = []
        conductivity_errors = []
        
        print("\nARRHENIUS ANALYSIS REPORT")
        print("═" * 70)
        
        # Process each component
        for R_vals, R_errs, label, marker in zip(R_values, R_err, labels, markers):
            print(f"\n{label} Analysis:")
            print("-" * 70)
            
            # Calculate conductivity and error propagation
            conductivity = (1/R_vals) * (thickness/A)
            
            # Error propagation if R_err is provided
            if R_errs is not None:
                # Relative errors
                rel_R_err = R_errs / R_vals
                rel_l_err = l_err / thickness
                rel_A_err = A_err / A
                
                # Total relative error using quadrature
                total_rel_err = np.sqrt(rel_R_err**2 + rel_l_err**2 + rel_A_err**2)
                
                # Absolute conductivity error
                cond_err = conductivity * total_rel_err
            else:
                cond_err = np.zeros_like(conductivity)
            
            # Store results
            conductivities.append(conductivity)
            conductivity_errors.append(cond_err)
            
            # Plot settings
            param_dict = {
                'marker': marker,
                'color': 'k',
                'ms': '6',
                'ls': '',
                'label': label,
                'mfc': 'grey'
            }
            
            # Plot and get activation energy
            a = fit.EA(ax, T_kelvin, conductivity, param_dict)
            
            # Print conductivity values at each temperature
            print("\nConductivity values:")
            print("-" * 70)
            print("Temperature (K)    Conductivity (S/cm)    Error (S/cm)     % Error")
            print("=" * 70)
            for t, c, e in zip(T_kelvin, conductivity, cond_err):
                percent_error = (e/c) * 100 if c != 0 else float('inf')
                print(f"{t:8.2f}         {c:10.3e}          {e:10.3e}     {percent_error:8.2f}")
            print("-" * 70 + "\n")
        
        # Save figure
        figname = f'Arrhenius_plot.svg'
        plt.savefig(figname, bbox_inches='tight', dpi=500)
        plt.show()
        
    finally:
        # Get report content and restore stdout
        report_content = output.getvalue()
        sys.stdout = old_stdout
        output.close()
        
        # Save report with

        report_file = f'Arrhenius_Analysis_Report.txt'
        
        # Write report
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
            
        # Print report and file location
        print(report_content)
        print(f"\nArrhenius analysis results have been saved to: {os.path.abspath(report_file)}")
    
    return conductivities, conductivity_errors

def C_eff(R_arrays, R_err_arrays, Q_arrays, Q_err_arrays, n_arrays, n_err_arrays, T, labels=None,
          error=None, boot=None, cov=None):
    """
    Calculate effective capacitance from multiple CPE components.

    C = (Q * R**(1 - n))**(1 / n) for a resistance in parallel with a CPE.

    The fitted R, Q and n of one branch are strongly correlated, so the
    uncertainty of C depends on how this correlation is treated. One of three
    methods is selected with the argument error:

    'bootstrap'  : C is calculated for every bootstrap refit (boot); the error
                   is the standard deviation of these values.
    'covariance' : first-order error propagation with the covariance matrix of
                   the fit (cov).
    'standard'   : first-order error propagation from the standard errors of
                   R, Q and n alone. The parameters are treated as independent
                   (no covariance terms), which overestimates the error when
                   Q and n are correlated.

    Parameters:
    -----------
    R_arrays : list of arrays
        List of resistance arrays for different components
    R_err_arrays : list of arrays
        List of resistance error arrays
    Q_arrays : list of arrays
        List of CPE coefficient arrays
    Q_err_arrays : list of arrays
        List of CPE coefficient error arrays
    n_arrays : list of arrays
        List of CPE exponent arrays
    n_err_arrays : list of arrays
        List of CPE exponent error arrays
    T : array
        Temperature values in Celsius
    labels : list, optional
        Labels for different components (default: ['Component 1', 'Component 2', ...])
    error : str, optional
        Method for the error of C: 'bootstrap', 'covariance' or 'standard'.
        If not given, 'bootstrap' is used when boot is passed, else
        'covariance' when cov is passed, else no error is calculated.
    boot : list of tuples, optional
        Needed for error='bootstrap'. One (R_samples, Q_samples, n_samples)
        tuple per component, taken from Batch_bootstrap or
        Single_chi_bootstrap. Each array has shape
        (n_boot, number of temperatures); a parameter shared by all
        temperatures has shape (n_boot,). The report also gives the 2.5 and
        97.5 percentiles of C.
    cov : list of arrays, optional
        Needed for error='covariance'. One covariance array per component,
        ordered (R, Q, n), with shape (number of temperatures, 3, 3) or
        (3, 3). C_err = sqrt(g^T cov g), where g is the gradient of C.

    For error='standard' only the standard errors are used:
        C_err = C * sqrt((Q_err/(n*Q))**2 + ((1-n)*R_err/(n*R))**2
                         + (ln(Q*R)*n_err/n**2)**2)

    Returns:
    --------
    list of tuples
        List of (C, C_err) pairs for each component. C_err is NaN when
        no error method is selected.
    """
    if error is None:
        if boot is not None:
            error = 'bootstrap'
        elif cov is not None:
            error = 'covariance'
    elif error not in ('bootstrap', 'covariance', 'standard'):
        raise ValueError("error must be 'bootstrap', 'covariance' or 'standard'")
    if error == 'bootstrap' and boot is None:
        raise ValueError("error='bootstrap' needs the refits in boot=")
    if error == 'covariance' and cov is None:
        raise ValueError("error='covariance' needs the covariance matrices in cov=")

    output = StringIO()
    old_stdout = sys.stdout
    sys.stdout = output
    
    try:
        # Set default labels if none provided
        if labels is None:
            labels = [f'Component {i+1}' for i in range(len(R_arrays))]
        
        print("\nEFFECTIVE CAPACITANCE ANALYSIS REPORT")
        print("═" * 70)
        
        # Store results
        all_results = []
        
        n_components = min(len(R_arrays), len(Q_arrays), len(n_arrays))
        boot = [None] * n_components if boot is None else list(boot)
        cov = [None] * n_components if cov is None else list(cov)
        if len(boot) < n_components or len(cov) < n_components:
            raise ValueError('boot and cov need one entry per component')

        # Process each component
        for R, R_err, Q, Q_err, n, n_err, label, boot_i, cov_i in zip(
            R_arrays, R_err_arrays, Q_arrays, Q_err_arrays,
            n_arrays, n_err_arrays, labels, boot, cov):

            print(f"\n{label} Analysis:")
            print("-" * 70)
            
            # Ensure inputs are numpy arrays
            R = np.atleast_1d(R)
            R_err = np.atleast_1d(R_err)
            Q = np.atleast_1d(Q)
            Q_err = np.atleast_1d(Q_err)
            n = np.atleast_1d(n)
            n_err = np.atleast_1d(n_err)
            T_kelvin = np.atleast_1d(T) + 273.15
            
            # Compute effective capacitance
            with np.errstate(divide='ignore', invalid='ignore'):
                C = np.where(n != 0, (Q * R**(1 - n))**(1 / n), 0)
            C = np.atleast_1d(C).astype(float)
            C_err = np.full(C.shape, np.nan)
            C_low = C_high = None
            Rb, Qb, nb = np.broadcast_arrays(R, Q, n, C)[:3]

            # Standard first-order propagation, R, Q and n treated as independent
            if error == 'standard':
                with np.errstate(divide='ignore', invalid='ignore'):
                    C_err = C * np.sqrt((Q_err / (nb * Qb))**2
                                        + ((1 - nb) * R_err / (nb * Rb))**2
                                        + (np.log(Qb * Rb) * n_err / nb**2)**2)

            # First-order propagation with the covariance matrix of (R, Q, n)
            elif error == 'covariance':
                cov_i = np.asarray(cov_i, dtype=float)
                if cov_i.shape[-2:] != (3, 3):
                    raise ValueError('each cov entry must have shape (3, 3) or (number of temperatures, 3, 3)')
                cov_i = np.broadcast_to(cov_i, C.shape + (3, 3))
                with np.errstate(divide='ignore', invalid='ignore'):
                    gradient = np.stack([C * (1 - nb) / (nb * Rb),
                                         C / (nb * Qb),
                                         -C * np.log(Qb * Rb) / nb**2], axis=-1)
                    C_err = np.sqrt(np.einsum('ti,tij,tj->t', gradient, cov_i, gradient))

            # Bootstrap: C of every refit
            elif error == 'bootstrap':
                R_s, Q_s, n_s = [np.asarray(a, dtype=float) for a in boot_i]
                R_s, Q_s, n_s = [a[:, None] if a.ndim == 1 else a for a in (R_s, Q_s, n_s)]
                with np.errstate(divide='ignore', invalid='ignore'):
                    C_s = (Q_s * R_s**(1 - n_s))**(1 / n_s)
                C_s = np.where(np.isfinite(C_s), C_s, np.nan)
                C_s = np.broadcast_to(C_s, (C_s.shape[0],) + C.shape)
                n_refits = C_s.shape[0]
                n_valid = np.sum(np.isfinite(C_s), axis=0)
                C_err = np.nanstd(C_s, axis=0, ddof=1)
                C_low, C_high = np.nanpercentile(C_s, [2.5, 97.5], axis=0)

            # Print results for this component
            print(f"\nCapacitance values for {label}:")
            if error == 'bootstrap':
                print(f"Error: standard deviation of {n_refits} bootstrap refits; "
                      "interval: 2.5 to 97.5 percentile")
                if np.any(n_valid < n_refits):
                    print(f"Refits without a valid capacitance: up to {n_refits - n_valid.min()} per temperature")
            elif error == 'covariance':
                print("Error: first-order propagation with the parameter covariance matrix")
            elif error == 'standard':
                print("Error: standard first-order propagation (independent parameters, no covariance)")
            else:
                print("Error: not calculated (select error='bootstrap', 'covariance' or 'standard')")

            header = "Temperature (K)    Capacitance (F)    Error (F)      % Error"
            if error == 'bootstrap':
                header += "    95 % interval (F)"
            print(header)
            print("=" * max(70, len(header)))

            for i, (ti, Ci, err) in enumerate(zip(T_kelvin, C, C_err)):
                percent_error = (err / Ci) * 100 if Ci != 0 else float('inf')
                line = f"{ti:8.2f}         {Ci:.3e}       {err:.3e}    {percent_error:8.2f}"
                if error == 'bootstrap':
                    line += f"    {C_low[i]:.3e} - {C_high[i]:.3e}"
                print(line)
            print("-" * max(70, len(header)))

            all_results.append((C, C_err))
        
    finally:
        # Get report content and restore stdout
        report_content = output.getvalue()
        sys.stdout = old_stdout
        output.close()
        
        # Save report with
        report_file = f'Effective_Capacitance_Values.txt'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        # Print report to screen
        print(report_content)
        print(f"\nEffective capacitance results saved to: {os.path.abspath(report_file)}")
    
    return all_results

