"""Pretrained property predictors for Chemperium.

Provides high-level predictor classes for common molecular properties:
- Thermo: Thermochemical properties (H298, S298, Cp, Gibbs energy)
- Liquid: General property predictor for any pretrained model
"""

from chemperium.data.load_data import DataLoader
from chemperium.data.load_test_data import read_csv, load_models, TestInputArguments
from chemperium.training.run import test_external_dataset
from chemperium.postprocessing.uncertainty_quantification import add_reliability_score
from chemperium.postprocessing.thermodynamics import *
from chemperium.molecule.batch import create_data_loader
from typing import Union, List, Tuple
import pandas as pd
import numpy as np
import numpy.typing as npt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn


class Thermo:
    """
    Thermodynamic property predictor using quantum chemistry-trained models.

    This class provides methods to predict enthalpies of formation, entropies,
    and Gibbs free energies at various temperatures. Models are pre-trained on
    quantum chemical calculations (G3MP2B3 or CBS-QB3) and can work with either
    2D (SMILES only) or 3D (with coordinates) molecular representations.

    For 3D models, predictions are residuals that must be combined with low-level
    theory (LLOT) estimates for absolute values.

    Args:
        method (str): Quantum chemical method used for training.
            Options: 'g3mp2b3', 'cbs-qb3'
        dimension (str): Molecular representation dimension.
            Options: '2d' (SMILES only), '3d' (requires coordinates)
        data_location (Union[str, None], optional): Path to model directory.
            If None, uses default package data location.

    Attributes:
        property (str): Property type ('Dh298').
        dimension (str): Input dimension ('2d' or '3d').
        method (str): QM method name.
        models (List[nn.Module]): Loaded neural network models.
        scaler (MinMaxScaler): Output scaler for denormalization.

    Example:
        >>> # 2D predictions (absolute values)
        >>> thermo_2d = Thermo(method='g3mp2b3', dimension='2d', data_location="../thermog3/")
        >>> h298 = thermo_2d.predict_enthalpy(['CCO', 'CC(C)O'])
        >>>
        >>> # 3D predictions (requires LLOT)
        >>> thermo_3d = Thermo(method='cbs-qb3', dimension='3d', data_location="../thermocbs/")
        >>> xyz = ["coordinates...", "coordinates..."]
        >>> llot = [-65.2, -72.1]  # B3LYP values in kcal/mol
        >>> h298 = thermo_3d.predict_enthalpy(['CCO', 'CC(C)O'], xyz=xyz, llot=llot)
    """

    def __init__(self, method: str, dimension: str, data_location: str):
        """
        :param method: A string with the quantum chemical method (currently supported: `g3mp2b3` and `cbs-qb3`)
        :param dimension: A string with the dimension of chemical information (`2d` or `3d`)
        """

        self.property = "Dh298"
        self.dimension = dimension
        self.inputs = TestInputArguments(dimension=self.dimension)

        self.method = method
        self.inputs.save_dir = data_location
        self.models, self.scaler = load_models(self.inputs)
        self.inputs.property = ['H298', 'S298', 'H298_residual',
                                'cp_25', 'cp_30', 'cp_40', 'cp_50',
                                'cp_60', 'cp_70', 'cp_80', 'cp_90',
                                'cp_100', 'cp_110', 'cp_120', 'cp_130',
                                'cp_140', 'cp_150', 'cp_175', 'cp_200',
                                'cp_225', 'cp_250', 'cp_275', 'cp_300',
                                'cp_325', 'cp_350', 'cp_375', 'cp_400',
                                'cp_425', 'cp_450', 'cp_475', 'cp_500',
                                'cp_525', 'cp_550', 'cp_575', 'cp_600',
                                'cp_650', 'cp_700', 'cp_750', 'cp_800',
                                'cp_850', 'cp_900', 'cp_950',
                                'cp_1000', 'cp_1050', 'cp_1100',
                                'cp_1150', 'cp_1200', 'cp_1250']

    def predict_enthalpy(self, smiles: Union[str, List[str]],
                         xyz: Union[str, List[str], None] = None,
                         llot: Union[float, List[float], None] = None,
                         t: float = 298.15,
                         quality_check: bool = False) -> pd.DataFrame:
        """
        Predict enthalpy of formation at specified temperature.

        For temperatures other than 298.15 K, uses NASA polynomial fitting
        of heat capacity predictions to extrapolate enthalpy values.

        Args:
            smiles (Union[str, List[str]]): SMILES string(s) of molecules.
                Can be a single string or list of strings.
            xyz (Union[str, List[str], None], optional): XYZ coordinate strings
                in standard XYZ format. Required for 3D models. Format:
                "num_atoms\\ntitle\\nelement x y z\\n..."
            llot (Union[float, List[float], None], optional): Low-level theory
                enthalpy estimates in kcal/mol. Required for 3D models to get
                absolute values. For 2D models, this is ignored.
            t (float, optional): Temperature in Kelvin. Defaults to 298.15.
                Range: 298.15 - 1500 K (limited by heat capacity fitting).
            quality_check (bool, optional): Add reliability score (0-4 stars)
                based on domain applicability. Defaults to False.

        Returns:
            pd.DataFrame: Predictions with columns:
                - smiles: Input SMILES
                - H{T}_prediction: Predicted enthalpy in kcal/mol
                - H{T}_uncertainty: Ensemble standard deviation
                - reliability: Domain applicability score (if quality_check=True)

        Raises:
            ValueError: If xyz is None for 3D models or llot is None for 3D
                predictions at T ≠ 298.15 K.

        Example:
            >>> # Standard enthalpy at 298 K
            >>> df = thermo.predict_enthalpy(['CCO', 'CC=O'])
            >>>
            >>> # Enthalpy at 500 K with quality check
            >>> df = thermo.predict_enthalpy(
            ...     smiles=['CCO'],
            ...     xyz=[xyz_string],
            ...     llot=[-56.2],
            ...     t=500,
            ...     quality_check=True
            ... )
            >>> print(df['H500_prediction'].values[0])  # kcal/mol
            -54.8

        Note:
            - 2D models directly predict absolute enthalpies
            - 3D models predict residuals: H_final = H_residual + H_llot
            - Uncertainty comes from ensemble standard deviation
            - NASA polynomials used for T-dependent extrapolation
        """

        df_pred, dl_test, llot = control_thermo_input(smiles, self.dimension, xyz, llot, t,
                                                      self.models, self.scaler, self.inputs, "h")

        if t == 298.15:
            if self.dimension == "2d":
                df_output = df_pred[["smiles", "H298_prediction", "H298_uncertainty"]].copy()
                if quality_check:
                    df_output[f"reliability"] = add_reliability_score(df_output["smiles"].tolist(),
                                                                      self.inputs.save_dir,
                                                                      df_output[f"H298_uncertainty"].tolist(),
                                                                      dl_test.df["RDMol"].tolist())
            elif llot is None:
                print(f"WARNING! Returning the residual between {self.method} and B3LYP in kcal/mol!")
                df_output = df_pred[["smiles", "H298_residual_prediction", "H298_residual_uncertainty"]].copy()
                if quality_check:
                    df_output[f"reliability"] = add_reliability_score(df_output["smiles"].tolist(),
                                                                      self.inputs.save_dir,
                                                                      df_output[f"H298_residual_uncertainty"].tolist(),
                                                                      dl_test.df["RDMol"].tolist())
            else:
                df_pred["H298_prediction"] = df_pred["H298_residual_prediction"].to_numpy() + llot
                df_pred["H298_uncertainty"] = df_pred["H298_residual_uncertainty"].to_numpy()
                df_output = df_pred[["smiles", "H298_prediction", "H298_uncertainty"]].copy()
                if quality_check:
                    df_output[f"reliability"] = add_reliability_score(df_output["smiles"].tolist(),
                                                                      self.inputs.save_dir,
                                                                      df_output[f"H298_uncertainty"].tolist(),
                                                                      dl_test.df["RDMol"].tolist())

        else:
            temperatures, cp_keys = get_heat_capacity_values(self.inputs)
            t_c = int(t)
            s298 = df_pred["S298_prediction"].to_numpy()
            cp = df_pred[cp_keys].to_numpy()

            if self.dimension == "2d":
                h298 = df_pred["H298_prediction"].to_numpy()
                unc = df_pred["H298_uncertainty"].to_numpy()

            else:
                h298 = df_pred["H298_residual_prediction"].to_numpy() + llot
                unc = df_pred["H298_residual_uncertainty"].to_numpy()

            nasa_coefficients = get_nasa_coefficients(temperatures, h298=h298, s298=s298, cp_values=cp)
            a1, a2, a3, a4, a5, a6, a7 = nasa_coefficients.T
            h = 1 / 1000 * enthalpy_fit(t, a1, a2, a3, a4, a5, a6) * 8.314 / 4.184
            df_output = df_pred[["smiles"]].copy()
            df_output[f"H{t_c}_prediction"] = h
            df_output[f"H{t_c}_uncertainty"] = unc
            if quality_check:
                df_output[f"reliability"] = add_reliability_score(df_output["smiles"].tolist(),
                                                                  self.inputs.save_dir,
                                                                  unc,
                                                                  dl_test.df["RDMol"].tolist())

        return df_output

    def predict_entropy(self, smiles: Union[str, List[str]],
                        xyz: Union[str, List[str], None] = None,
                        t: float = 298.15,
                        quality_check: bool = False) -> pd.DataFrame:

        """
        Predict absolute entropy at specified temperature.

        Uses statistical mechanics and NASA polynomial fitting for temperature
        dependence. Includes all contributions (translational, rotational,
        vibrational, electronic).

        Args:
            smiles (Union[str, List[str]]): SMILES string(s) of molecules.
            xyz (Union[str, List[str], None], optional): XYZ coordinates
                for 3D models. Not required for 2D models.
            t (float, optional): Temperature in Kelvin. Defaults to 298.15.
                Range: 298.15 - 1500 K.
            quality_check (bool, optional): Add reliability score based on
                domain applicability. Defaults to False.

        Returns:
            pd.DataFrame: Predictions with columns:
                - smiles: Input SMILES
                - S{T}_prediction: Predicted entropy in cal/(mol·K)
                - S{T}_uncertainty: Ensemble standard deviation
                - reliability: Domain score (if quality_check=True)

        Example:
            >>> # Room temperature entropy
            >>> df = thermo.predict_entropy(['c1ccccc1', 'CC(C)(C)C'])
            >>> print(df['S298_prediction'].values)  # cal/(mol·K)
            [64.8, 72.1]
            >>>
            >>> # High temperature entropy
            >>> df = thermo.predict_entropy(['CH4'], t=1000)
            >>> print(df['S1000_prediction'].values[0])
            58.2

        Note:
            - Entropy predictions are absolute (not residuals)
            - Based on statistical mechanical calculations
            - Includes symmetry corrections
        """

        df_pred, dl_test, llot = control_thermo_input(smiles, self.dimension, xyz, None, t,
                                                      self.models, self.scaler, self.inputs, "s")

        if t == 298.15:
            df_output = df_pred[["smiles", "S298_prediction", "S298_uncertainty"]].copy()
            if quality_check:
                df_output[f"reliability"] = add_reliability_score(df_output["smiles"].tolist(),
                                                                  self.inputs.save_dir,
                                                                  df_output[f"S298_uncertainty"].tolist(),
                                                                  dl_test.df["RDMol"].tolist())

        else:
            temperatures, cp_keys = get_heat_capacity_values(self.inputs)
            s298 = df_pred["S298_prediction"].to_numpy()

            a1, a2, a3, a4, a5 = get_cp_coefficients(temperatures, df_pred[cp_keys].to_numpy() * (4.184 / 8.314))
            a7 = s298 * (4.184 / 8.314) - entropy_fit(298.15, a1, a2, a3, a4, a5, 0)
            s = entropy_fit(t, a1, a2, a3, a4, a5, a7) * 8.314 / 4.184

            df_output = df_pred[["smiles"]].copy()
            t_c = int(t)
            df_output[f"S{t_c}_prediction"] = s
            df_output[f"S{t_c}_uncertainty"] = df_pred["S298_uncertainty"].to_numpy()
            if quality_check:
                df_output[f"reliability"] = add_reliability_score(df_output["smiles"].tolist(),
                                                                  self.inputs.save_dir,
                                                                  df_output[f"S{t_c}_uncertainty"].tolist(),
                                                                  dl_test.df["RDMol"].tolist())

        return df_output

    def predict_gibbs(self,
                      smiles: Union[str, List[str]],
                      xyz: Union[str, List[str], None] = None,
                      llot: Union[float, List[float], None] = None,
                      t: float = 298.15,
                      quality_check: bool = False) -> pd.DataFrame:
        """
        Predict Gibbs free energy of formation at specified temperature.

        Calculates G = H - T*S using predicted enthalpy and entropy values.
        Provides a complete thermodynamic description.

        Args:
            smiles (Union[str, List[str]]): SMILES string(s) of molecules.
            xyz (Union[str, List[str], None], optional): XYZ coordinates
                for 3D models.
            llot (Union[float, List[float], None], optional): Low-level
                theory enthalpy for 3D models (kcal/mol).
            t (float, optional): Temperature in Kelvin. Defaults to 298.15.
            quality_check (bool, optional): Add reliability scores.
                Defaults to False.

        Returns:
            pd.DataFrame: Complete thermodynamic data with columns:
                - smiles: Input SMILES
                - G{T}_prediction: Gibbs energy in kcal/mol
                - H{T}_prediction: Enthalpy in kcal/mol
                - S{T}_prediction: Entropy in cal/(mol·K)
                - H{T}_uncertainty: Enthalpy uncertainty
                - S{T}_uncertainty: Entropy uncertainty
                - H{T}_reliability: Enthalpy domain score (if quality_check)
                - S{T}_reliability: Entropy domain score (if quality_check)

        Example:
            >>> # Standard Gibbs energy
            >>> df = thermo.predict_gibbs(['CCO', 'CC(C)O'])
            >>>
            >>> # Combustion temperature analysis
            >>> temps = [298.15, 500, 1000, 1500]
            >>> for t in temps:
            ...     df = thermo.predict_gibbs(['CH4'], t=t)
            ...     print(f"T={t}K: ΔG°f = {df['G{int(t)}_prediction'].values[0]:.1f} kcal/mol")

        Note:
            - G calculated as H - T*S/1000 (unit conversion included)
            - Uncertainties provided for both H and S components
            - Useful for reaction equilibrium calculations
        """

        df_pred, dl_test, llot = control_thermo_input(smiles, self.dimension, xyz, llot, t,
                                                      self.models, self.scaler, self.inputs, "g")
        t_c = int(t)
        df_enthalpy = self.predict_enthalpy(smiles, xyz, llot, t, quality_check)
        df_entropy = self.predict_entropy(smiles, xyz, t, quality_check)

        df_gibbs = df_enthalpy.copy()
        df_gibbs[f"S{t_c}_prediction"] = df_entropy[f"S{t_c}_prediction"].to_numpy()
        df_gibbs[f"S{t_c}_uncertainty"] = df_entropy[f"S{t_c}_uncertainty"].to_numpy()
        h = df_gibbs[f"H{t_c}_prediction"].to_numpy()
        s = df_gibbs[f"S{t_c}_prediction"].to_numpy()
        df_gibbs[f"G{t_c}_prediction"] = h - t * 0.001 * s

        if quality_check:
            df_gibbs[f"H{t_c}_reliability"] = df_enthalpy["reliability"].tolist()
            df_gibbs[f"S{t_c}_reliability"] = df_entropy["reliability"].tolist()

            df_output = df_gibbs[["smiles", f"G{t_c}_prediction",
                                  f"H{t_c}_prediction", f"S{t_c}_prediction",
                                  f"H{t_c}_uncertainty", f"S{t_c}_uncertainty",
                                  f"H{t_c}_reliability", f"S{t_c}_reliability"]]
        else:
            df_output = df_gibbs[["smiles", f"G{t_c}_prediction",
                                  f"H{t_c}_prediction", f"S{t_c}_prediction",
                                  f"H{t_c}_uncertainty", f"S{t_c}_uncertainty"]]

        return df_output

    def predict_heat_capacity(self, smiles: Union[str, List[str]],
                              xyz: Union[str, List[str], None] = None,
                              t: float = 298.15,
                              quality_check: bool = False) -> pd.DataFrame:
        """
        Predict heat capacity at specified temperature.

        Args:
            smiles: SMILES string(s)
            xyz: XYZ coordinates for 3D models
            t: Temperature in Kelvin
            quality_check: Add reliability score

        Returns:
            pd.DataFrame: Cp predictions in cal/(mol·K)
        """

        df_pred, dl_test, _ = control_thermo_input(smiles, self.dimension, xyz, None, t,
                                                   self.models, self.scaler, self.inputs, "cp")

        temperatures, cp_keys = get_heat_capacity_values(self.inputs)
        cp_values = df_pred[cp_keys].to_numpy()

        # Fit polynomial to get Cp at any temperature
        a1, a2, a3, a4, a5 = get_cp_coefficients(temperatures, cp_values)
        cp_at_t = cp_fit(t, a1, a2, a3, a4, a5)

        t_c = int(t)
        df_output = df_pred[["smiles"]].copy()
        df_output[f"Cp{t_c}_prediction"] = cp_at_t

        # Use uncertainty from nearest temperature point
        temp_idx = np.argmin(np.abs(temperatures - t))
        df_output[f"Cp{t_c}_uncertainty"] = df_pred[f"{self.inputs.property[3 + temp_idx]}_uncertainty"].to_numpy()

        if quality_check:
            df_output["reliability"] = add_reliability_score(
                df_output["smiles"].tolist(),
                self.inputs.save_dir,
                df_output[f"Cp{t_c}_uncertainty"].tolist(),
                dl_test.df["RDMol"].tolist()
            )

        return df_output

    def get_nasa_polynomials(self,
                             names: Union[str, List[str]],
                             smiles: Union[str, List[str]],
                             xyz: Union[str, List[str], None] = None,
                             llot: Union[float, List[float], None] = None,
                             chemkin: bool = False) -> Union[str, npt.NDArray[np.float64]]:
        """
        Generate NASA polynomial coefficients for thermodynamic properties.

        Fits heat capacity data to NASA 7-coefficient polynomials used in
        combustion modeling. Compatible with CHEMKIN and similar software.

        Args:
            names (Union[str, List[str]]): Species names for CHEMKIN format.
                Maximum 18 characters per name.
            smiles (Union[str, List[str]]): SMILES strings of molecules.
            xyz (Union[str, List[str], None], optional): XYZ coordinates
                for 3D models.
            llot (Union[float, List[float], None], optional): Low-level
                theory enthalpies for 3D models.
            chemkin (bool, optional): Return formatted CHEMKIN thermo file
                instead of raw coefficients. Defaults to False.

        Returns:
            Union[str, npt.NDArray[np.float64]]:
                - If chemkin=True: Formatted CHEMKIN thermo entries
                - If chemkin=False: Array of coefficients (N×7) where
                  columns are [a1, a2, a3, a4, a5, a6, a7]

        Raises:
            ValueError: If molecule has >4 different element types
                (CHEMKIN format limitation).

        Example:
            >>> # Get raw NASA coefficients
            >>> names = ['ETHANOL', 'PROPANOL']
            >>> smiles = ['CCO', 'CCCO']
            >>> coeffs = thermo.get_nasa_polynomials(names, smiles)
            >>> print(coeffs.shape)  # (2, 7)
            >>>
            >>> # Generate CHEMKIN file
            >>> chemkin_str = thermo.get_nasa_polynomials(
            ...     names=['CH4', 'C2H6'],
            ...     smiles=['C', 'CC'],
            ...     chemkin=True
            ... )
            >>> with open('thermo.dat', 'w') as f:
            ...     f.write(chemkin_str)

        Note:
            NASA polynomial form:
            Cp/R = a1 + a2*T + a3*T² + a4*T³ + a5*T⁴
            H/RT = a1 + a2*T/2 + a3*T²/3 + a4*T³/4 + a5*T⁴/5 + a6/T
            S/R = a1*ln(T) + a2*T + a3*T²/2 + a4*T³/3 + a5*T⁴/4 + a7
        """

        df_pred, dl_test, llot = control_thermo_input(smiles, self.dimension, xyz, llot, 300,
                                                      self.models, self.scaler, self.inputs, "h")
        mols = dl_test.df["RDMol"].tolist()
        temperatures, cp_keys = get_heat_capacity_values(self.inputs)

        if self.dimension == "2d":
            nasa_coefficients = get_nasa_coefficients(temperatures, h298=df_pred["H298_prediction"].to_numpy(),
                                                      s298=df_pred["S298_prediction"].to_numpy(),
                                                      cp_values=df_pred[cp_keys].to_numpy())

        else:
            h298 = df_pred["H298_residual_prediction"].to_numpy() + llot
            nasa_coefficients = get_nasa_coefficients(temperatures, h298=h298,
                                                      s298=df_pred["S298_prediction"].to_numpy(),
                                                      cp_values=df_pred[cp_keys].to_numpy())

        if chemkin:
            if type(names) is str and type(smiles) is str:
                chemkin_data = get_chemkin_file(name=names, smiles=smiles, method=self.method,
                                                mol=mols[0], nasa_coefficients=nasa_coefficients[0])
            else:
                chemkin_data = ""
                for i in range(len(names)):
                    ck = get_chemkin_file(name=names[i], smiles=smiles[i], method=self.method,
                                          mol=mols[i], nasa_coefficients=nasa_coefficients[i])
                    chemkin_data += ck
            return chemkin_data
        else:
            return nasa_coefficients.astype(np.float64)


class Liquid:
    """
    Liquid-phase thermodynamic property predictor.

    Predicts properties relevant to liquid phase behavior and phase transitions.
    Models are trained on experimental data with 2D or 3D molecular representations.

    Args:
        prop: Property to predict. Options are 'bp' (normal boiling point in K),
            'tc' (critical temperature in K), 'pc' (critical pressure in bar),
            'vc' (critical volume in cm3/mol), 'logp' (octanol-water partition
            coefficient), or 'logs' (aqueous solubility in log mol/L).
        dimension: Molecular representation. Use '2d' for SMILES only or
            '3d' for models requiring coordinates.
        data_location: Model directory path. If None, uses default location.

    Attributes:
        property (str): Property being predicted.
        dimension (str): Input dimension.
        models (List[nn.Module]): Ensemble of neural networks.
        scaler (MinMaxScaler): Output transformation.

    Example:
        >>> bp_model = Liquid(prop='bp', dimension='2d')
        >>> df = bp_model.predict(['CCO', 'CC(C)O', 'c1ccccc1'])
        >>> print(df[['smiles', 'bp_prediction', 'bp_uncertainty']])
    """

    def __init__(self,
                 prop: str,
                 dimension: str,
                 data_location: Union[str, None] = None):
        """
        :param prop: A string with the property to predict
        (currently supported: `bp`, `tc`, `pc`, `vp`, `logp`, `logs`)
        :param dimension: A string with the dimension of chemical information (`2d` or `3d`)
        """

        self.property = prop
        self.dimension = dimension
        self.inputs = TestInputArguments(dimension=self.dimension)
        self.inputs.property = [self.property]
        self.inputs.save_dir = data_location
        self.models, self.scaler = load_models(self.inputs)

    def predict(self,
                smiles: Union[str, List[str]],
                xyz: Union[str, List[str], None] = None) -> pd.DataFrame:
        """
        Predict liquid-phase property for given molecules.

        Args:
            smiles (Union[str, List[str]]): SMILES string(s) of molecules.
            xyz (Union[str, List[str], None], optional): XYZ coordinates
                for 3D models. Must match order of SMILES.

        Returns:
            pd.DataFrame: Predictions with columns:
                - smiles: Input SMILES
                - {prop}_prediction: Predicted property value
                - {prop}_uncertainty: Ensemble standard deviation

        Raises:
            ValueError: If xyz is None for 3D models.

        Example:
            >>> # Single molecule
            >>> df = model.predict('CCO')
            >>>
            >>> # Multiple molecules with coordinates
            >>> smiles = ['CCO', 'CC(C)O']
            >>> xyz = [ethanol_xyz, propanol_xyz]
            >>> df = model.predict(smiles, xyz=xyz)
            >>>
            >>> # Extract predictions with uncertainty
            >>> for idx, row in df.iterrows():
            ...     print(f"{row['smiles']}: {row['bp_prediction']:.1f} ± "
            ...           f"{row['bp_uncertainty']:.1f} K")

        Note:
            - Units depend on property (see class docstring)
            - 3D models often more accurate but require geometry
            - Uncertainty from ensemble standard deviation
        """

        if self.dimension == "3d" and xyz is None:
            raise ValueError("Parameter xyz cannot be None! "
                             "You have to provide 3D coordinates to make predictions with a 3D model.")

        df_out = check_input(smiles, xyz, self.inputs)

        dl_test = DataLoader(input_pars=self.inputs, transfer=False, test=True, df=df_out)
        dl_test.scaler = self.scaler
        df_pred = test_external_dataset(self.models, self.scaler, self.inputs, dl_test, return_results=True)
        return df_pred


class Representation:
    """
    Learned molecular fingerprint generator.

    Extracts learned representations from the penultimate layer of a
    neural network trained on COSMO-RS properties. These representations
    capture complex molecular features useful for transfer learning.

    The representation is a 256-dimensional vector encoding molecular
    structure and properties, suitable for transfer learning to new
    properties, molecular similarity analysis, chemical space
    visualization, and property interpolation.

    Args:
        data_location: Model directory path. If None, uses default location.

    Attributes:
        models (List[nn.Module]): Pre-trained MPNN model.
        scaler (MinMaxScaler): Feature scaler.
        device (torch.device): Computation device (CPU/GPU).

    Example:
        >>> rep = Representation()
        >>> smiles, features = rep.predict(['CCO', 'CC(C)O', 'c1ccccc1'])
        >>> print(features.shape)  # (3, 256)
    """

    def __init__(self,
                 data_location: Union[str, None] = None):
        """Initialize the legacy MPNN representation extractor.

        Args:
            data_location: Path to the trained COSMO-property MPNN model
                directory. ``None`` falls back to the bundled default
                location.
        """

        self.inputs = TestInputArguments("2d")

        self.inputs.property = ['Tb', 'cP', 'cT', 'cV', 'cTb',
                                'Area', 'sig1', 'sig2', 'sig3',
                                'sig4', 'sig5', 'sig6', 'E_vdw',
                                'av_dE', 'E_diel', 'E_ring', 'Volume',
                                'area_n', 'area_p', 'mu_gas',
                                'Hb_acc1', 'Hb_acc2', 'Hb_acc3', 'Hb_acc4', 'Hb_acc5',
                                'Hb_don1', 'Hb_don2', 'Hb_don3', 'Hb_don4', 'Hb_don5',
                                'charge_n', 'charge_p', 'log(KOC)', 'logP(BB)',
                                'Abraham_A', 'Abraham_B', 'Abraham_E', 'Abraham_S', 'Abraham_Vx',
                                'logS(Water)', 'Hsolv(Water)', 'logP(CS2-Water)', 'logP(Gas-Water)',
                                'logK(Cell-Water)', 'logP(CCl4-Water)', 'logP(Et2O-Water)',
                                'logP(PGDP-Water)', 'logP(Skin-Water)', 'Percent-IntAbsorb',
                                'logP(CHCl3-Water)', 'logP(CH2Cl2-Water)', 'logP(Hexane-Water)',
                                'logP(Acetone-Water)', 'logP(Benzene-Water)', 'logP(Heptane-Water)',
                                'logP(Toluene-Water)', 'logP(OliveOil-Water)', 'logP(Isooctane-Water)',
                                'logP(Hexadecane-Water)', 'logP(Cyclohexane-Water)', 'logP(Octanol-dry-Water)',
                                'logP(Octanol-wet-Water)', 'logP(OleylAlcohol-Water)']

        self.inputs.ensemble = False
        if data_location is None:
            self.inputs.save_dir = self.inputs.dir + f"/cosmo/2d"
        else:
            self.inputs.save_dir = data_location + f"/caesar-data/cosmo/2d"
        self.models, self.scaler = load_models(self.inputs)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def predict(self,
                smiles: Union[str, List[str]]) -> Tuple[npt.NDArray, npt.NDArray[np.float64]]:
        """
        Generate learned molecular fingerprints.

        Extracts representations from the readout layer of the pre-trained
        MPNN, providing a fixed-length encoding of molecular structure.

        Args:
            smiles: SMILES string(s) to encode. Can be a single string or
                list of strings.

        Returns:
            Tuple of (parsed_smiles, representations). parsed_smiles is an
            array of successfully parsed SMILES strings. representations is
            an array of learned representations with shape (N, 256).

        Raises:
            IndexError: If smiles is not str or list of str.

        Example:
            >>> smiles, rep = model.predict('CCO')
            >>> print(rep.shape)  # (1, 256)
        """

        if type(smiles) is str:
            df_out = read_csv(self.inputs, smiles=[smiles])
        elif type(smiles) is list:
            df_out = read_csv(self.inputs, smiles=smiles)
        else:
            raise IndexError(f"Type {type(smiles)} is not supported for parameter smiles.")

        dl_test = DataLoader(input_pars=self.inputs, transfer=False, test=True, df=df_out)
        dl_test.scaler = self.scaler

        # Get the readout layer name and extract representations
        model = self.models[0]
        model.eval()
        model = model.to(self.device)
        
        # Create data loader
        data_loader = create_data_loader(dl_test.graphs, np.array([]), 
                                       batch_size=self.inputs.batch_size, shuffle=False)
        
        all_representations = []
        
        with torch.no_grad():
            for batch in data_loader:
                # MPNN batch
                atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                atom_neighbors, atom_bond_neighbors, mol_features, _ = batch
                
                # Move to device
                atom_features = atom_features.to(self.device)
                bond_features = bond_features.to(self.device)
                bond_pairs = bond_pairs.to(self.device)
                xyz = xyz.to(self.device)
                bond_neighbors = bond_neighbors.to(self.device)
                atom_neighbors = atom_neighbors.to(self.device)
                atom_bond_neighbors = atom_bond_neighbors.to(self.device)
                mol_features = mol_features.to(self.device)
                
                # Get message passing output
                bond_representations = model.message_passing(
                    bond_features, bond_pairs, bond_neighbors, atom_neighbors, xyz
                )
                
                # Get readout output (this is the representation)
                representation = model.readout(bond_representations, atom_features, atom_bond_neighbors)
                
                all_representations.append(representation.cpu().numpy())
        
        # Concatenate all representations
        test_predictions = np.concatenate(all_representations, axis=0).astype(np.float64)

        return dl_test.smiles, test_predictions


def control_thermo_input(
        smiles: Union[List[str], str],
        dim: str,
        xyz: Union[None, List[str], str],
        llot: Union[None, float, List[float], npt.NDArray[np.float64]],
        t: float,
        models: List[nn.Module],
        scaler: MinMaxScaler,
        inputs: TestInputArguments,
        prop: str,
) -> Tuple[pd.DataFrame, DataLoader, Union[None, float, List[float], npt.NDArray[np.float64]]]:

    """
    Validate and prepare thermodynamic prediction inputs.

    Performs input validation and creates data structures needed for
    thermodynamic property predictions.

    Args:
        smiles: SMILES string(s).
        dim: Dimensionality ('2d' or '3d').
        xyz: XYZ coordinates for 3D.
        llot: Low-level theory estimates.
        t: Temperature in Kelvin.
        models: Loaded models.
        scaler: Output scaler.
        inputs: Configuration.
        prop: Property type ('h', 'g', 's').

    Returns:
        Tuple of (predictions DataFrame, data loader, processed llot).

    Raises:
        ValueError: If required inputs are missing.
    """

    if dim == "3d" and xyz is None:
        raise ValueError("Parameter xyz cannot be None! "
                         "You have to provide 3D coordinates to make predictions with a 3D model.")

    elif dim == "3d" and t != 298.15 and llot is None and prop in ["h", "g"]:
        raise ValueError("Please provide low level-of-theory Dh298 estimate "
                         "to calculate enthalpies of formation at temperatures other than 298.15 K.")

    df_out = check_input(smiles, xyz, inputs)

    dl_test = DataLoader(input_pars=inputs, transfer=False, test=True, df=df_out)
    dl_test.scaler = scaler
    df_pred = test_external_dataset(models, scaler, inputs, dl_test, return_results=True)

    return df_pred, dl_test, llot


def get_heat_capacity_values(inputs: TestInputArguments) -> Tuple[npt.NDArray[np.float64], List[str]]:
    """
    Get temperature grid and heat capacity column names.

    Returns:
        Tuple[npt.NDArray[np.float64], List[str]]:
            - Temperature array from 298-1523 K
            - List of Cp prediction column names
    """

    temperatures = np.array([298.15, 303.15, 313.15, 323.15, 333.15, 343.15, 353.15,
                             363.15, 373.15, 383.15, 393.15, 403.15, 413.15, 423.15,
                             448.15, 473.15, 498.15, 523.15, 548.15, 573.15, 598.15,
                             623.15, 648.15, 673.15, 698.15, 723.15, 748.15, 773.15,
                             798.15, 823.15, 848.15, 873.15, 923.15, 973.15, 1023.15,
                             1073.15, 1123.15, 1173.15, 1223.15, 1273.15, 1323.15, 1373.15,
                             1423.15, 1473.15, 1523.15])
    cp_keys = [f"{key}_prediction" for key in inputs.property[3:]]
    return temperatures.astype(np.float64), cp_keys


def check_input(smiles: Union[List[str], str],
                xyz: Union[None, List[str], str],
                inputs: TestInputArguments) -> pd.DataFrame:
    """
    Validate and format input SMILES and coordinates.

    Args:
        smiles: SMILES string(s).
        xyz: Optional XYZ coordinates.
        inputs: Configuration.

    Returns:
        pd.DataFrame: Formatted input data.

    Raises:
        IndexError: If input types are incompatible.
    """

    if type(smiles) is str and type(xyz) is str:
        df_out = read_csv(inputs, smiles=[smiles], xyz_list=[str(xyz)])
    elif type(smiles) is list and type(xyz) is list:
        df_out = read_csv(inputs, smiles=smiles, xyz_list=xyz)
    elif type(smiles) is list and xyz is None:
        df_out = read_csv(inputs, smiles=smiles, xyz_list=None)
    elif type(smiles) is str and xyz is None:
        df_out = read_csv(inputs, smiles=[smiles], xyz_list=None)
    else:
        raise IndexError(f"Type {type(smiles)} is not supported for parameter smiles.")

    return df_out
