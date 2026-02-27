import numpy as np
from auto_uncertainties import Uncertainty
import gc
from IPython.display import clear_output
from scipy.optimize import curve_fit
from math import isnan

#TODO: add support for turning Pauli twirling on/off
#TODO: add support for turning benchmark and bias mitigation circuits on/off

def postprocess(result, settings, filepath, from_file=False):

    if sum([1 for s in [settings.zne, settings.iczne, settings.bnzne] if s == True]) == 0:
        raise ValueError('All QEM settings (ZNE, iczne, bnzne) are turned off!')
    
    expectation_values = {}

    # Regular ZNE post-processing:
    if settings.zne:

        zne_data = postprocess_zne(result, settings, filepath, from_file)
        expectation_values['ZNE'] = zne_data

    if settings.iczne:

        iczne_data = postprocess_iczne(result, settings, filepath, from_file)
        expectation_values['iczne'] = iczne_data

    if settings.bnzne:

        bnzne_data = postprocess_bnzne(result, settings, filepath, from_file)
        expectation_values['bnZNE'] = bnzne_data

    clear_output(wait=True)
    print('Done!')

    return expectation_values


def postprocess_zne(result, settings, filepath, from_file=False):

    ncirc = settings.ncirc
    if settings.trex:
        trex_circs = result[:ncirc]
    else:
        trex_circs = []

    if not from_file:

        # Separate KI and BM circs
        zne_results = result[ncirc:7*ncirc]
        ki_zne_results = trex_circs + zne_results[::2]
        bm_zne_results = trex_circs + zne_results[1::2]

        # Undo TREX (if applicable) and separate into ZNE levels
        clear_output(wait=True)
        print('ZNE: Undoing TREX and separating counts into ZNE levels...')
        ki_zne_processed = process_zne_results(ki_zne_results, settings)
        bm_zne_processed = process_zne_results(bm_zne_results, settings)

        # Estimate noise-scaled expectation values
        ki_zne_vals = get_scaled_zne_expectation_values(ki_zne_processed, settings, average=True, string='ZNE KI')
        save_scaled_zne_vals(ki_zne_vals, filepath+'_ki_zne_vals.npy')
        bm_zne_vals = get_scaled_zne_expectation_values(bm_zne_processed, settings, average=True, string='ZNE BM')
        save_scaled_zne_vals(bm_zne_vals, filepath+'_bm_zne_vals.npy')

    else:
        ki_zne_vals = load_scaled_zne_vals(filepath+'_ki_zne_vals.npy')
        bm_zne_vals = load_scaled_zne_vals(filepath+'_bm_zne_vals.npy')

    # Do the extrapolation and bias-mitigation
    clear_output(wait=True)
    print('ZNE: Running extrapolation and bias mitigation...')
    zne_data = zne_extrapolation_with_bias_mitigation(
        settings,
        ki_zne_vals, 
        bm_zne_vals, 
        ki_noise_factors=settings.zne_levels, 
        bm_noise_factors=settings.zne_levels, 
        )
    
    return zne_data

def postprocess_iczne(result, settings, filepath, from_file=False):

    ncirc = settings.ncirc
    if settings.trex:
        trex_circs = result[:ncirc]
    else:
        trex_circs = []
    
    if not from_file:

        # Separate KI and BM circs
        zne_results = result[ncirc:7*ncirc]
        ki_zne_results = trex_circs + zne_results[::2]
        bm_zne_results = trex_circs + zne_results[1::2]

        # Undo TREX and separate into ZNE levels
        clear_output(wait=True)
        print('iczne: Undoing TREX and separating counts into ZNE levels...')
        ki_zne_processed = process_zne_results(ki_zne_results, settings)
        bm_zne_processed = process_zne_results(bm_zne_results, settings)

        # Calculate expectation values for ZNE levels seprately for each Pauli twirling instance
        ki_zne_vals = get_scaled_zne_expectation_values(ki_zne_processed, settings, average=False, string='KI')
        save_scaled_zne_vals(ki_zne_vals, filepath+'_ki_iczne_bnzne_vals.npy')
        bm_zne_vals = get_scaled_zne_expectation_values(bm_zne_processed, settings, average=False, string='BM')
        save_scaled_zne_vals(bm_zne_vals, filepath+'_bm_iczne_bnzne_vals.npy')

    else:

        ki_zne_vals = load_scaled_zne_vals(filepath+'_ki_iczne_bnzne_vals.npy')
        bm_zne_vals = load_scaled_zne_vals(filepath+'_bm_iczne_bnzne_vals.npy')

    # Calculate error rates using iczne reversed circuits
    iczne_results = result[7*ncirc:13*ncirc]
    ki_iczne_results = trex_circs + iczne_results[::2]
    bm_iczne_results = trex_circs + iczne_results[1::2]
    ki_iczne_processed = process_zne_results(ki_iczne_results, settings)
    bm_iczne_processed = process_zne_results(bm_iczne_results, settings)
    ki_error_rates = get_iczne_error_rates(ki_iczne_processed, settings, qubits=[i for i in range(settings.num_qubits)], use_p0=False)
    bm_error_rates = get_iczne_error_rates(bm_iczne_processed, settings, qubits=[i for i in range(settings.num_qubits)], use_p0=False)


    # If doing the bnZNE error calculation

    # clear_output(wait=True)
    # print('bnzne: running error rate calculation and extrapolation')
    # # Do error rate calculation and extrapolation        
    # bnzne_data_ki = bnzne_extrapolation(ki_iczne_processed, ki_zne_vals, settings)
    # bnzne_data_bm = bnzne_extrapolation(bm_iczne_processed, bm_zne_vals, settings)
    # bnzne_data_mit = []
    # for i in range(len(settings.observables)):
    #     if bnzne_data_ki[i] != None and bnzne_data_bm[i] != None:
    #         bnzne_data_mit.append(bnzne_data_ki[i]/bnzne_data_bm[i])
    #     else:
    #         bnzne_data_mit.append(None)


    # return [bnzne_data_ki, bnzne_data_bm, bnzne_data_mit]

    clear_output(wait=True)
    print('iczne: Running extrapolation and bias mitigation...')
    iczne_data = iczne_extrapolation_with_bias_mitigation(
        settings=settings,
        ki_zne_vals=ki_zne_vals,
        bm_zne_vals=bm_zne_vals,
        ki_error_rates=ki_error_rates, 
        bm_error_rates=bm_error_rates
        )
    
    return iczne_data

def postprocess_bnzne(result, settings, filepath, from_file=False):

    ncirc = settings.ncirc
    if settings.trex:
        trex_circs = result[:ncirc]
    else:
        trex_circs = []

    # Separate KI and BM circs
    zne_results = result[ncirc:7*ncirc]
    ki_zne_results = trex_circs + zne_results[::2]
    bm_zne_results = trex_circs + zne_results[1::2]

    # Undo TREX and separate into ZNE levels
    clear_output(wait=True)
    print('bnzne: Undoing TREX and separating counts into ZNE levels...')
    ki_zne_processed = process_zne_results(ki_zne_results, settings)
    bm_zne_processed = process_zne_results(bm_zne_results, settings)

    if not from_file and not settings.iczne:
        # Calculate noise scaled expectation values for ZNE levels seprately for each Pauli twirling instance
        ki_zne_vals = get_scaled_zne_expectation_values(ki_zne_processed, settings, average=False, string='KI')
        save_scaled_zne_vals(ki_zne_vals, filepath+'_ki_iczne_bnzne_vals.npy')
        bm_zne_vals = get_scaled_zne_expectation_values(bm_zne_processed, settings, average=False, string='BM')
        save_scaled_zne_vals(bm_zne_vals, filepath+'_bm_iczne_bnzne_vals.npy')

    else:
        ki_zne_vals = load_scaled_zne_vals(filepath+'_ki_iczne_bnzne_vals.npy')
        bm_zne_vals = load_scaled_zne_vals(filepath+'_bm_iczne_bnzne_vals.npy')

    clear_output(wait=True)
    print('bnzne: running error rate calculation and extrapolation')
    # Do error rate calculation and extrapolation        
    bnzne_data_ki = bnzne_extrapolation(bm_zne_processed, ki_zne_vals, settings)
    bnzne_data_bm = bnzne_extrapolation(bm_zne_processed, bm_zne_vals, settings)
    bnzne_data_mit = []
    for i in range(len(settings.observables)):
        if bnzne_data_ki[i] != None and bnzne_data_bm[i] != None:
            bnzne_data_mit.append(bnzne_data_ki[i]/bnzne_data_bm[i])
        else:
            bnzne_data_mit.append(None)


    return [bnzne_data_ki, bnzne_data_bm, bnzne_data_mit]

def save_scaled_zne_vals(processed_zne_vals, filename):
    new = []
    for i in range(len(processed_zne_vals)):
        d = {'zne_level_1':[], 'zne_level_3': [], 'zne_level_5':[]}
        vals = processed_zne_vals[i]
        for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
            if type(vals[level]) == list:
                new_list = []
                for j in range(len(vals[level])):
                    mean, std = vals[level][j].value, vals[level][j].error
                    new_list.append([mean, std])
                d[level].append(new_list)
            else:
                mean, std = vals[level].value, vals[level].error
                d[level] = [mean, std]
        new.append(d)
    np.save(filename, new, allow_pickle=True)

def load_scaled_zne_vals(filename):
    vals = np.load(filename, allow_pickle=True)
    out = []
    for val in vals:
        d = {}
        for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
            if len(val[level]) == 1:
                val[level] = val[level][0]
            if len(val[level]) > 2:
                new_list = []
                for j in range(len(val[level])):
                    mean, std = val[level][j]
                    new_list.append(Uncertainty(mean, std))
                d[level] = (new_list)
            else:
                mean, std = val[level]
                d[level] = Uncertainty(mean, std)
        out.append(d)
    return out

def Z_observable_binary(obs):
    # Input: string of form 'IIZZIZI...' 
    O = []
    for i in range(len(obs)):
        if obs[i] == 'Z':
            O.append(1)
        elif obs[i] == 'I':
            O.append(0)
        else:
            raise ValueError('Input observable string should contain I and Z but found ' + obs[i])
    return O

def proc_counts( counts, num_shots, Pq, trex = False, bm_flags=None):
    flipper = np.zeros(len(Pq))

    if bm_flags != None:
        for i in range(len(bm_flags)):
            flipper[i] += int(bm_flags[i]) 
    elif trex:
        for qubit,gate in enumerate(Pq):
            if(gate=='X'):
                flipper[qubit] += 1
    
    count_data = [num_shots] # number of shots and tuples of weights and bit vectors 
    for k in counts.keys():
        num_counts = counts[k]
        N = len(k)
        vec = np.zeros(N)
        for i in range(N):
            vec[i] = int(k[i])
        if trex:
            count_data += [ (num_counts/num_shots, (vec + flipper)%2 ) ]
        else:
            count_data += [ (num_counts/num_shots, vec ) ]
    return count_data


# go through measured data and flip the values, reorganize into vectors
def process_zne_results( result, settings ):
    """
    Reorganizes the counts and labels them in a manner conducive to calculating expectation values

    Parameters
    ----------
    result : output of job.result()
    settings : EMSettings Object

    Returns
    -------
    data : dict
        if trex, will have two entries "trex_calibration_counts" and "trex_circuit_counts", it not trex will have "circuit_counts"
        structure is
        -> *_counts: dict with entries zne_level_{settings.zne_levels}
            -> zne_level_*: list with number of shots and settings.ncirc tuples. Each tuple corresponds to measurement results for a given circuit
                            one tuple for each measurement, the first is the quasi-probability, the second is the measured bit string in vector form. 
                            the vector form of the measured bitsrting is least significant bit on the far right. 

    """
    data = dict()
    circuit_data = dict()
    for l in settings.zne_levels:
        circuit_data["zne_level_"+str(l)] = []
    if settings.trex:
        calib_data = []
        for r in result:
            # Retrieve counts
            if 'c' in dir(r.data):
                n_shots = r.data.c.num_shots
                counts = r.data.c.get_counts()
            elif 'measure' in dir(r.data):
                n_shots = r.data.measure.num_shots
                counts = r.data.measure.get_counts()
            elif 'meas' in dir(r.data):
                n_shots = r.data.meas.num_shots
                counts = r.data.meas.get_counts()

            # TREX calibration run
            if "trex_calibration" in r.metadata["circuit_metadata"]:
                Pq = r.metadata["circuit_metadata"]["trex_calibration"]
                calib_data +=  [proc_counts(counts, n_shots, Pq, trex = True)]
            # Regular circuit run
            else:
                Pq = r.metadata["circuit_metadata"]["trex"]
                l = r.metadata["circuit_metadata"]["zne_level"]
                if "benchmark_flags" in r.metadata["circuit_metadata"]:
                    bm_flags = r.metadata["circuit_metadata"]["benchmark_flags"][::-1]
                else:
                    bm_flags = None
                circuit_data["zne_level_"+str(l)] += [proc_counts(counts, n_shots, Pq, trex = True, bm_flags=bm_flags)]

        data["trex_calibration_counts"] = calib_data
        data["trex_circuit_counts"] = circuit_data
    else:
        # use TREX estimation formula with string being all 1
        ones = np.ones(result[0].data.measure.num_bits)
        for r in result:
            if 'c' in dir(r.data):
                n_shots = r.data.c.num_shots
                counts = r.data.c.get_counts()
            elif 'measure' in dir(r.data):
                n_shots = r.data.measure.num_shots
                counts = r.data.measure.get_counts()
            elif 'meas' in dir(r.data):
                n_shots = r.data.meas.num_shots
                counts = r.data.meas.get_counts()
            l = r.metadata["circuit_metadata"]["zne_level"]
            circuit_data["zne_level_"+str(l)] += [proc_counts(counts, n_shots, ["I" for i in range(r.data.measure.num_bits)], trex = False)]
            
        data["circuit_counts"] = circuit_data

    return data


def expect( circuit_counts, pauli_bit ):
    pauli_bit = np.flip(pauli_bit)
    n_shots = circuit_counts[0]
    expect = 0
    error = 0
    for circuit in circuit_counts:
        n_shots = circuit[0]
        error += 1/np.sqrt(n_shots)
        val = 0
        for outcome in circuit[1:]:
            prob = outcome[0]
            string = outcome[1]
            val += prob*(-1)**(string.T@pauli_bit)
        expect += val

    expect /= len(circuit_counts)
    error /= len(circuit_counts)
    #del  circuit_counts, pauli_bit, n_shots, circuit, val, outcome, prob, string
    return Uncertainty(expect,error)


def estimate( data, pauli_bit, settings ):
    """
    takes data from process_results(job.result(),settings), and the bit string representation of the observable in the Z basis.
    Averages and backs out TREX results.

    Parameters
    ----------
    data : dictionary from process_results of counts
        if trex, will have two entries "trex_calibration_counts" and "trex_circuit_counts", it not trex will have "circuit_counts"
    pauli_bit : np.ndarray 
        Vector of non-zero pauli weights, assuming basis transformations done in circuit.
        e.g. XYZIIY => np.array([1,1,1,0,0,1]), with qubit 0 being the leftmost, i.e. least significant bit
    settings : EMSettings
        settings option

    Returns
    -------
    out : dict
        dictionary with keys zne_level_{settings.zne_levels} for the error at each zne_level

    """
    out = dict()
    if settings.trex:
        calib = expect(data["trex_calibration_counts"], pauli_bit)
        for l in settings.zne_levels:
            out["zne_level_"+str(l)] = expect(data["trex_circuit_counts"]["zne_level_"+str(l)], pauli_bit)/calib
    else:
        for l in settings.zne_levels:
            out["zne_level_"+str(l)] = expect(data["circuit_counts"]["zne_level_"+str(l)], pauli_bit)
    
    del data, pauli_bit, settings, calib, l
    return out


def get_scaled_vals(processed, obs, settings, average=True):
    if average:
        data_est = estimate(processed,np.array(obs),settings)
    else:
        data_est = {'zne_level_1':[], 'zne_level_3':[], 'zne_level_5':[]}
        for i in range(settings.ncirc):
            processed_small = {}
            processed_small['trex_calibration_counts'] = processed['trex_calibration_counts']
            processed_small['trex_circuit_counts'] = {}
            for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
                processed_small['trex_circuit_counts'][level] = [processed['trex_circuit_counts'][level][i]]
            data_est_small = estimate(processed_small,np.array(obs),settings)
            for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
                data_est[level].append(data_est_small[level])
    
    del processed, obs, settings, average
    return data_est


def get_scaled_zne_expectation_values(zne_processed, settings, average=True, string=''):

    observables = settings.observables

    zne_vals = []

    for i, obs in enumerate(observables):

        observable_binary = Z_observable_binary(obs)
        data_est = get_scaled_vals(zne_processed, observable_binary, settings, average)
        zne_vals.append(data_est)

        del data_est, observable_binary

        clear_output(wait=True)
        print('Calculating ' + string + ' expectation values: ' + str(int(100*(i+1)/len(observables))) + '%')

    del zne_processed, settings, average, string
    gc.collect()

    return zne_vals


def linear_fit(x,*args):
    return args[1]*x + args[0]


def exponential_fit(x,*args):
    return args[0] * np.exp(args[1] * x) #+ args[2]


def polynomial_fit(x, *args):
    return np.polyval(args, x)


def estimate_f0(x_data, y_data, fit_func, p0=None, uncertainty=False):
    
    # Clean y_data
    y_data_new = []
    x_data_new = []
    for i in range(len(y_data)):
        if not isnan(y_data[i].value) and not isnan(y_data[i].error):
            x_data_new.append(x_data[i])
            y_data_new.append(y_data[i])

    if uncertainty:
        popt, pcov = curve_fit(fit_func, x_data, [y.value for y in y_data], sigma=[y.error for y in y_data], absolute_sigma=True, p0=p0)
        if np.inf in popt or np.inf in pcov:
            popt, pcov = curve_fit(fit_func, x_data, [y.value for y in y_data], p0=p0)
    else:
        popt, pcov = curve_fit(fit_func, x_data, y_data, p0=p0)

    return popt, pcov


def fit_with_error(x_data, y_data, x0, uncertainty=False, fit='exponential'):

    if fit == 'exponential':
        fit_func = exponential_fit
        p0 = [1,1]#[1,1,1]#[1,-0.25,0]
    elif fit == 'linear':
        fit_func = linear_fit
        p0 = [1,-0.25]
    elif len(fit) == 2 and fit[0] == 'polynomial' and type(fit[1]) == int:
        fit_func = polynomial_fit
        p0 = np.ones(fit[1]+1)
    else:
        raise ValueError('Fitting type ' + str(fit) + ' not recognised. Options are "exponential", "linear" or ("polynomial", n) where n has type int.')

    # if fit == 'exponential':
    #     try:
    #         popt, pcov = estimate_f0(x_data, y_data, fit_func, p0, uncertainty)
    #         value = fit_func(x0, *popt)
    #         #assert np.linalg.norm(pcov) < 1
    #     except:
    #         fit_func = linear_fit
    #         p0 = [1,-0.25]
    #         popt, pcov = estimate_f0(x_data, y_data, fit_func, p0, uncertainty)
    #         value = fit_func(x0, *popt)
    # else:
    #     popt, pcov = estimate_f0(x_data, y_data, fit_func, p0, uncertainty)
    
    if uncertainty:
            popt, pcov = curve_fit(fit_func, x_data, [y.value for y in y_data], sigma=[y.error for y in y_data], absolute_sigma=True, p0=p0)
            if np.inf in popt or np.inf in pcov:
                popt, pcov = curve_fit(fit_func, x_data, [y.value for y in y_data], p0=p0)
    else:
        popt, pcov = curve_fit(fit_func, x_data, y_data, p0=p0)

    value = fit_func(x0, *popt)

    if np.inf in popt:
        return None
        #std_dev = np.std([y.std for y in y_data])
    else:
        std_dev = float(np.sqrt(np.diag(pcov))[0])
        return Uncertainty(value, std_dev)


def zne_extrapolation_with_bias_mitigation(settings, ki_zne_vals, bm_zne_vals, ki_noise_factors, bm_noise_factors):

    fit = settings.zne_fit
    observables = settings.observables

    ki_data = []
    bm_data = []
    mit_data = []

    for i in range(len(observables)):
        
        ki_f1, ki_f3, ki_f5 = ki_zne_vals[i]['zne_level_1'], ki_zne_vals[i]['zne_level_3'], ki_zne_vals[i]['zne_level_5']
        bm_f1, bm_f3, bm_f5 = bm_zne_vals[i]['zne_level_1'], bm_zne_vals[i]['zne_level_3'], bm_zne_vals[i]['zne_level_5']
        # QEM on KI
        ki_extrap = fit_with_error(x_data = ki_noise_factors, y_data = [ki_f1, ki_f3, ki_f5], x0=0, uncertainty=True, fit=fit)
        ki_data.append(ki_extrap)
        # QEM on BM
        bm_extrap = fit_with_error(x_data = bm_noise_factors, y_data = [bm_f1, bm_f3, bm_f5], x0=0, uncertainty=True, fit=fit)
        bm_data.append(bm_extrap) 
        
        # Bias mitigation on KI
        if ki_extrap != None and bm_extrap != None:
            mit_extrap = ki_extrap/bm_extrap
        else:
            mit_extrap = None
        mit_data.append(mit_extrap)

    data = [ki_data, bm_data, mit_data]
    return data

# Error calculation from IC-ZNE paper
def calc_P0_iczne(counts, qubits):
    # Counts assumed list of form [total_counts, (p1, array([0,0,...])), (p2, array(...)), ...]
    # as is returned from process_results
    strings_obtained = [x[1] for x in counts[1:]]
    P0 = 0
    for i, string in enumerate(strings_obtained):
        if all([string[q] == 0 for q in qubits]):
            P0 += counts[i+1][0]

    return P0

# As per iczne paper
def calc_error_rate(p0, q):
    q = 1 # <------------------------
    if type(p0)== np.ndarray:
        return np.array([calc_error_rate(p00,q) for p00 in p0])
    q2 = 2**q
    if p0>1/q2:
        return ( 1 - np.sqrt( p0 - ( (1-p0)/q2) ) )/(1+(1/q2))
    else:
        return (1-p0)/(1+p0)
    
# Scalable error calculation method
def calc_P0_bnzne(counts, qubits):
    # Counts assumed list of form [total_counts, (p1, array([0,0,...])), (p2, array(...)), ...]
    # as is returned from process_results
    strings_obtained = [x[1] for x in counts[1:]]
    P0 = 1
    for q in qubits:
        prob = 0
        for i, string in enumerate(strings_obtained):
            if string[q] == 0:
                prob += counts[i+1][0]
        P0 *= prob

    return P0

def get_iczne_error_rates(iczne_processed, settings, qubits, use_p0=False):

    num_qubits = settings.num_qubits
    num_circs = settings.ncirc

    error_rates = {}
    for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
        error_rates_zne_level = []

        for i in range(num_circs):
            
            if settings.use_iczne_error_calculation:
                p0 = calc_P0_iczne(iczne_processed['trex_circuit_counts'][level][i], qubits=qubits)
            else:
                p0 = calc_P0_bnzne(iczne_processed['trex_circuit_counts'][level][i], qubits=qubits)
            
            if use_p0:
                error = 1-p0
            else:
                error = calc_error_rate(p0, num_qubits)
            error_rates_zne_level.append(error)
        
        error_rates[level] = error_rates_zne_level

    return error_rates


def iczne_extrapolation_with_bias_mitigation(settings, ki_zne_vals, bm_zne_vals, ki_error_rates, bm_error_rates):
    ncirc = settings.ncirc
    fit = settings.iczne_fit

    ki_data = []
    bm_data = []
    mit_data = []

    # For each datapoint:
    for i in range(len(settings.observables)):

        ki_x_data = []
        ki_y_data = []
        bm_x_data = []
        bm_y_data = []

        for j in range(ncirc):

            for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:

                ki_y_data.append(ki_zne_vals[i][level][j])
                ki_x_data.append(ki_error_rates[level][j])
                bm_y_data.append(bm_zne_vals[i][level][j])
                bm_x_data.append(bm_error_rates[level][j])

        # Extrapolate using all datapoints
        ki_extrap = fit_with_error(ki_x_data, ki_y_data, x0=0, uncertainty=True, fit=fit)
        bm_extrap = fit_with_error(bm_x_data, bm_y_data, x0=0, uncertainty=True, fit=fit)

        if ki_extrap != None and bm_extrap != None:
            mit_extrap = ki_extrap/bm_extrap
        else:
            mit_extrap = None

        ki_data.append(ki_extrap)
        bm_data.append(bm_extrap)
        mit_data.append(mit_extrap)

    data = [ki_data, bm_data, mit_data]
    return data

def observable_non_trivial_qubits(obs):
    qubits = []
    for i in range(len(obs)):
        if obs[i] != 'I':
            qubits.append(i)
    return qubits

def bnzne_extrapolation(zne_processed, zne_vals, settings):

    fit = settings.bnzne_fit

    if settings.bnzne_averaging:
        zne_vals2 = []
        for x in range(len(zne_vals)):
            zne_vals_small = {}
            for j in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
                zne_vals_small[j] = [np.mean([zne_vals[x][j][i] for i in range(len(zne_vals[x][j]))])]
            zne_vals2.append(zne_vals_small)
        zne_vals = zne_vals2


    bnzne_data = []

    for i_obs, obs in enumerate(settings.observables):

        # Calculate error rates for qubits measured by observable
        qubits = observable_non_trivial_qubits(obs)

        bm_error_rates = get_iczne_error_rates(zne_processed, settings, qubits=qubits, use_p0=True)
        if settings.bnzne_averaging:
            bm_error_rates2 = {}
            for j in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
                bm_error_rates2[j] = [np.mean(bm_error_rates[j])]
            bm_error_rates = bm_error_rates2

        ki_vals = zne_vals[i_obs]

        x_data = []
        y_data = []
        for level in ['zne_level_1', 'zne_level_3', 'zne_level_5']:
            for i in range(len(bm_error_rates[level])):
                x_data.append(bm_error_rates[level][i])
                y_data.append(ki_vals[level][i])
        
        val = fit_with_error(x_data, y_data, 0, uncertainty=True, fit=fit)

        bnzne_data.append(val)

    return bnzne_data

def mean_fidelity(*args):
    vals, exacts = args
    n = len(exacts)
    mean = np.mean([vals[i]/exacts[i] for i in range(n) if vals[i] != None])
    return mean

def rmse(*args):
    vals, exacts = args
    n = len(exacts)
    return ((1/n)*sum([(vals[i]-exacts[i])**2 for i in range(n) if vals[i] != None]))**0.5

def calc_table_data(data, settings, accuracy_measure):
    exacts = settings.exact_values
    table = {'ZNE (KI)':{}, 'ZNE (BM)':{}, 'ZNE (b-mit)':{}, 'bnZNE (KI)':{}, 'bnZNE (BM)':{}, 'bnZNE (b-mit)':{}}
    for method in ['ZNE','bnZNE']:
        for fit in ['exponential', 'linear']:

            settings.zne_fit = fit
            settings.bmzne_fit = fit
            ki_data, bm_data, mit_data = data[method]
            
            ki_data2, bm_data2, mit_data2 = [], [], []

            # Data filtering
            for i in range(len(ki_data)):
                conds1 = [
                    ki_data[i] != None,
                    bm_data[i] != None,
                    mit_data[i] != None,
                ]
                if all(conds1):
                    conds2 = [
                        ki_data[i].value < 1.25,
                        ki_data[i].value > 0.3,
                        bm_data[i].value < 1.25,
                        bm_data[i].value > 0.3,
                        not isnan(ki_data[i].value),
                        not isnan(bm_data[i].value),
                        not isnan(ki_data[i].error),
                        not isnan(bm_data[i].error)
                    ]
                    if all(conds2):
                        ki_data2.append(ki_data[i])
                        bm_data2.append(bm_data[i])
                        mit_data2.append(mit_data[i])
                    else:
                        ki_data2.append(None)
                        bm_data2.append(None)
                        mit_data2.append(None)
                else:
                    ki_data2.append(None)
                    bm_data2.append(None)
                    mit_data2.append(None)
            ki_data, bm_data, mit_data = ki_data2, bm_data2, mit_data2

            acc_ki = accuracy_measure(ki_data, exacts)
            acc_bm = accuracy_measure(bm_data, [1]*len(bm_data))
            acc_mit = accuracy_measure(mit_data, exacts)

            table[method+' (KI)'][fit] = acc_ki
            table[method+' (BM)'][fit] = acc_bm
            table[method+' (b-mit)'][fit] = acc_mit

    return table