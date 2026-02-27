#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 15 10:57:33 2023

@author: live_ke
"""

# TODO: add option to save/load Settings to/from file


import sys, re

from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeTorino, FakeKyiv
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.ibm_backend import IBMBackend


def parse_bool( val ):
    if(val == 'True'):
        val = True
    elif(val == 'False'):
        val = False
    else:
        print('True/False value not given!')
        sys.exit()
    return val

def check_pull( line, string ):
    val = None
    if(string in line):
        val = re.sub(r"[\n\t\s]*", "", line[line.find('=')+1:])
    return val

fakeBackends = {
    "FakeKyiv" : FakeKyiv(),
    "FakeTorino" : FakeTorino(),
}

class Settings( ):
    """
    Settings for Error Mitigation
    
    Parameters
    ----------
    **kwargs
        trex : bool
            Whether to do Twirled Readout Error Extinction. Default False.
        twirl : bool
            Whether to do Pauli Twirling to enforce stochastic Pauli Noise Channels. Default False.
        base_ol : int
            Base optimization level for transpiler, currently based on Qiskit 0.45. 
            Expects int in [0,3]. 0 should not be used unless you know what you're doing. Default 3.
        dd : bool
            Whether to do Dynamical Decoupling. Currently not working for most hardware. Default False.
        zne : bool
            Whether to do Zero Noise Extrapolation. Currently implemented via redundant cx gates. Default False.
        ncirc : int
            Number of circuits to use in trex/twirl. Default 16
        backend : bool
            Choice of backend. For simulations or debug runs, use 'Fake_simulator'. Default 'Fake_simulator'.
        zne_levels : list[int]
            Number of redundant two qubit gates to use in zne. Default [1,3,5]
        num_shots : int
            Number of shots to sample circuits. Distributed across ncirc. Default 1e5
        debug : bool
            Sets all parameters to default.
        bm_type: string
            The type of benchmarking circuit produced. Options are 'ibm', 'pauli' or 'entangling'. 
        app_params: list
            A list of parameters (typically angles) for the application circuits.
    
    Attributes
    ----------
    See parameters. Additional attributes include:
        keys : list[str]
            keys expected in file which can be used to initialize settings.
        backend : QiskitBackend
            Either a simulator or a real qiskit backend.
    
    
    Methods
    -------
        default()
            Set default
        from_dict( dict )
            Returns to default and sets from dictionary containing expected kwargs
        from_file( str )
            Sets default and sets from file with structure 
                key = value
    """
    def __init__( self, **kwargs ):
        self.keys =  ['trex', 'twirl', 'base_ol', 'dd', 'zne', 'iczne', 'ncirc', 'backend']
        self.keys += ['zne_levels', 'num_shots', 'num_qubits', 'app_exact_z_values','zne_fit','app_name','iczne_fit', 'bnzne_fit']
        self.keys += ['bm_type']
        self.from_dict( kwargs )
        
        self.self_consistency( )
    
    def default( self ):
        """
        Generate all internal attributes besides keys. 

        Returns
        -------
        None.

        """
        self.trex = True
        self.twirl = True
        self.base_ol = 3
        self.dd = True
        self.zne = False
        self.iczne = False
        self.bnzne = False
        self.ncirc = 16
        self.backend = 'FakeTorino'
        self.zne_levels = [1,3,5]
        self.num_shots = int(1.6e4)
        self.simulator = None
        self.num_qubits = 100
        self.exact_values = None
        self.zne_fit = 'exponential'
        self.iczne_fit = 'linear'
        self.bnzne_fit = 'linear'
        self.app_name = 'ki'
        self.bm_type = 'ibm'
        self.app_params = []
        self.num_bm_circs = 1
        self.observables = None
        self.use_iczne_error_calculation = False
        self.bnzne_averaging = False
        
        
    def from_dict( self, dictionary ):
        self.default()
        for key, value in dictionary.items():
            key = key.lower()
            
            if( key == 'file' ):
                self.from_file( value )
                break
            
            if( key == 'debug' ):
                self.default( )
                break
            
            if( key == 'trex' ):
                self.trex = value
            
            if( key == 'twirl' ):
                self.twirl = value
            
            if( key == 'base_ol' ):
                self.base_ol = value
            
            if( key == 'dd' ):
                self.dd = value
            
            if( key == 'zne' ):
                self.zne = value

            if( key == 'iczne' ):
                self.iczne = value
                
            if( key == 'bnzne' ):
                self.bnzne = value
                
            if( key == 'ncirc' ):
                self.ncirc = value
                
            if( key == 'backend' ):
                self.backend = value
                
            if( key == 'zne_levels' ):
                self.zne_levels = value
            
            if( key == 'num_shots' ):
                self.num_shots = value

            if( key == 'num_qubits' ):
                self.num_qubits = value

            if( key == 'exact_values' ):
                self.exact_values = value

            if( key == 'zne_fit' ):
                self.zne_fit = value

            if( key == 'iczne_fit' ):
                self.iczne_fit = value

            if( key == 'bnzne_fit' ):
                self.bnzne_fit = value

            if( key == 'app_name' ):
                self.app_name = value

            if( key == 'bm_type' ):
                self.bm_type = value

            if (key == 'app_params'):
                self.app_params = value

            if (key == 'num_bm_circs'):
                self.num_bm_circs = value

            if (key == 'use_iczne_error_calculation'):
                self.use_iczne_error_calculation = value
            
            if( key == 'bnzne_averaging' ):
                self.bnzne_averaging = value
            
    def from_file( self, file ):
        params = dict()
        with open(file,'r') as f:
            for lineNo, line in enumerate(f):
                for key in self.keys:
                    tmp = check_pull( line, key )
                    if(tmp != None):
                        params[key] = tmp
                        
        self.from_dict( params )
    
    def self_consistency( self ):
        if( self.zne ):
            if( self.zne_levels == None ):
                self.zne_levels = [1,3,5]
        else:
            if( self.zne_levels == None ):
                self.zne_levels == [1]
        
        if( (self.trex or self.twirl) and self.ncirc == 1 ):
            sys.exit('Manual TREX or CX Twirls must have more than one sampled circuit')
        
        if(type(self.backend)!=IBMBackend or 'Fake' in self.backend):       
            if('ibm' in self.backend):
                #APITOKEN = ''
                
                #QiskitRuntimeService.save_account(channel='ibm_quantum', token=APITOKEN, overwrite = True)
                
                service = QiskitRuntimeService(
                    channel='ibm_cloud',
                )
                self.backend = service.backend( self.backend )
            else:
                if( 'Fake' in self.backend ):
                    self.backend = fakeBackends[self.backend]
                    if "ecr" in self.backend.operation_names:
                        self.gate_twirl = "ecr"
                    elif "cz" in self.backend.operation_names:
                        self.gate_twirl = "cz"
                    self.backend = AerSimulator.from_backend( self.backend )
                else:
                    self.backend = AerSimulator.from_backend( self.backend )
        
    def print( self ):
        print('trex: \t\t\t',       self.trex)
        print('twirl: \t\t\t',      self.twirl)
        print('base_ol: \t\t',      self.base_ol)
        print('dd: \t\t\t\t',       self.dd)
        print('zne: \t\t\t',        self.zne)
        print('zne_fit: ',          self.zne_fit)
        print('iczne: \t\t\t',        self.iczne)
        print('iczne_fit: ',          self.iczne_fit)
        print('bnzne: \t\t\t',        self.bnzne)
        print('bnzne_fit: \t\t\t',   self.bnzne_fit)
        print('ncirc: \t\t\t',      self.ncirc)
        print('backend: \t\t',      self.backend.name)
        print('zne_levels: \t\t',    self.zne_levels)
        print('num_shots: \t\t',    self.num_shots)
        print('app_name: \t\t\t', self.app_name)
        print('app_params: \t\t\t', self.app_params)
        print('app_exact_z_values: ', self.app_exact_z_values)
        print('bm_type: \t\t\t', self.bm_type)
        print('num_bm_circs: \t\t', self.num_bm_circs)