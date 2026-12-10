'''
add to .env file:
OUTPUT_PATH="/data/"
STATIC_PATH="/report_data/"
'''
import re
import os
import json
import logging
import random
import numpy as np
import nibabel as nib
from enum import Enum
from pathlib import Path
from typing import Dict, Any, List
import shutil
import subprocess
import dotenv
dotenv.load_dotenv()
from datetime import datetime
from pydicom import Dataset
from pydicom.uid import PositronEmissionTomographyImageStorage, CTImageStorage, MRImageStorage, EnhancedMRImageStorage
import pe2i_petct_functions as node_functions
from pe2i_environment import environment as env
# import report_node ## future to divide functions in multiple files
# import prediction_node ## future to divide functions in multiple files
import dicomnode
import dicomnode.server
from dicomnode.dicom import HashingIdentifier
from dicomnode.dicom.dimse import Address
from dicomnode.server.input_container import InputContainer
from dicomnode.server.input import AbstractInput
from dicomnode.server.output import DicomOutput, MultiOutput
from dicomnode.server.nodes import AbstractQueuedPipeline
from dicomnode.server.processor import AbstractProcessor
from dicomnode.server.grinders import NiftiGrinder, ManyGrinder, IdentityGrinder
from dicomnode.dicom.blueprints import Blueprint, StaticElement, CopyElement, FunctionalElement, get_today, get_time
from dicomnode.dicom.blueprints.secondary_image_report_blueprint import SECONDARY_IMAGE_REPORT_BLUEPRINT
#from dicomnode.dicom.blueprints.error_blueprint_english import ERROR_BLUEPRINT
from dicomnode.lib.logging import LoggerConfig
from dicomnode.dicom.dicom_factory import DicomFactory
from dicomnode.lib.validators import RegexValidator, NegatedValidator, CaselessRegexValidator, OptionsValidator
import pydicom.config
import warnings
# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydicom")
# Your pydicom configuration
pydicom.config.convert_wrong_length_to_UN = True



OUTPUT_PATH = env.OUTPUT_PATH
factory  = DicomFactory()
#error_blueprint = ERROR_BLUEPRINT

PET_ARCHIVE = Address('172.16.82.177', 11112, 'GAUSS') # These should be  in .env

DICOM_ROUTER = Address('10.143.10.61', 104, 'VIPDICOM')

BISPEBJERG_SCANNER_1 = Address('172.23.48.81', 104, 'BFHKFNM7101')
BISPEBJERG_SCANNER_2 = Address('172.23.48.82', 104, 'BFHKFNM7102')
BISPEBJERG_SCANNER_3 = Address('172.23.48.83', 104, 'BFHKFNMMI1')
BISPEBJERG_PET_ARCHIVE = Address('172.23.48.110', 11112, 'BBHKFNMOSIRIX')
BISPEBJERG_PROD_ARCHIVE = Address('172.23.48.76', 11112, 'BBHKFAGW1')

AARHUS_ARCHIVE = Address('195.80.249.41', 10505, "DKAUHNUPOTS04")

REGION_SYD_ARCHIVE = Address('195.80.251.179', 2104, "rsydvnaFIR" )

NORD_JYLLAND_ARCHIVE = Address('195.80.246.50', 2350, "STORE_04_SCP")

PATIENT_IDENTIFYING_TAG = (0x0010_0020) # Patient ID Remember to hash this!


class Destination(Enum):
  # Values in enum are meanless
  Rigshospitalet = 1
  Bispebjerg  = 2
  Aarhus = 3
  NordJylland = 4
  RegionSyd = 5

def dataset_destination(datasets: List[Dataset]) -> Destination:
  """Determines the endpoint that we should send data to"""
  ref = datasets[0]

  institution = ref.InstitutionName

  accession_number: str = ref.AccessionNumber if 'AccessionNumber' in ref else ""

  if institution == "Hospitalsbyen" or accession_number.startswith("RH."):
    return Destination.NordJylland

  if institution == 'Nuklearmedicin':
    return Destination.Rigshospitalet

  if institution == 'AUH':
     return Destination.Aarhus

  if 'Bispebjerg' in institution:
    return Destination.Bispebjerg

  if 'Region Syd' in institution:
    return Destination.RegionSyd # Should be region SYD

  if 'OUH' in institution:
    return Destination.RegionSyd # Should be region Syd

  return Destination.Rigshospitalet


class MyCTInput(AbstractInput):
    """
    Handles input data for CT images.
    """

    enforce_single_series = True
    enforce_single_study_date = True

    def validate(self) -> bool:
        maxInstanceNumber = -1

        # Iterate through datasets to find the maximum instance number
        for dataset in self:
            maxInstanceNumber = max(maxInstanceNumber, dataset.InstanceNumber)

        # Check if the number of images matches the maximum instance number
        return self.images == maxInstanceNumber

    # Image grinder object for processing NIfTI images
    image_grinder = ManyGrinder(NiftiGrinder(), IdentityGrinder())

    # Required DICOM tags and their expected values
    required_values = {
        0x00080016 : CTImageStorage,
        0x00080060 : "CT",  # DICOM Modality Tag
        0x0008_103E : NegatedValidator(
           OptionsValidator(["topogram", "scout"], CaselessRegexValidator)
        )

    }

class MyPETInput(AbstractInput):
    """
    Handles input data for PET images.
    """

    enforce_single_series = True
    enforce_single_study_date = True

    def validate(self) -> bool:
        maxInstanceNumber = -1
        # Iterate through datasets to find the maximum instance number
        for dataset in self:
            maxInstanceNumber = max(maxInstanceNumber, dataset.InstanceNumber)
        # Check if the number of images matches the maximum instance number
        return self.images == maxInstanceNumber


    # Image grinder object for processing NIfTI images
    image_grinder = NiftiGrinder()

    # Required DICOM tags and their expected values
    required_values = {
        0x00080016 : PositronEmissionTomographyImageStorage,
        0x00080060 : "PT"  # DICOM Modality Tag
    }


class MyMRInput(AbstractInput):
    """
    Handles input data for PET images.
    """

    enforce_single_series = True
    enforce_single_study_date = True

    def validate(self) -> bool:
        minInstanceNumber = 1000
        maxInstanceNumber = -1
        # Iterate through datasets to find the maximum instance number
        for dataset in self:
            maxInstanceNumber = max(maxInstanceNumber, dataset.InstanceNumber)
            minInstanceNumber = min(minInstanceNumber, dataset.InstanceNumber)
        # Check if the number of images matches the maximum instance number (+1 DD starts with 0)
        if minInstanceNumber == 0:
            return self.images == maxInstanceNumber + 1
        elif minInstanceNumber == 1:
            return self.images == maxInstanceNumber
        return False

    # Image grinder object for processing NIfTI images
    image_grinder = ManyGrinder(NiftiGrinder(), IdentityGrinder())

    # Required DICOM tags and their expected values
    required_values = {
        0x00080016 : MRImageStorage,
    }

class MyEnhancedMRInput(AbstractInput):
    enforce_single_series = True
    enforce_single_study_date = True

    def validate(self):
      return self.images > 0

    image_grinder = ManyGrinder(NiftiGrinder(), IdentityGrinder())

    required_values = {
       0x0008_0016 : EnhancedMRImageStorage
    }



AE_TITLE = "PE2IPETCTNODE"

endpoint = Address('10.49.144.35', 104, "VIA2") ## TODO move into .env

class Pe2iPetCtNode(AbstractQueuedPipeline):
    """
    Main pipeline node for processing PET and CT data, and generating reports.
    """
    # Factory for creating DICOM objects
    dicom_factory = factory

    # Path for logging output
    #log_path: str = "/home/zuza/pe2i/pe2ipetctnode.log"

    # AE Title for DICOM nodes (Application Entity Title)
    ae_title: str = "PE2IPETCTNODE"

    # Directory for processing output
    processing_directory = env.OUTPUT_PATH
    data_directory = env.STORAGE_PATH
    # Network settings
    port: int = 1131
    # port: int = 1337

    patient_identifier_tag = PATIENT_IDENTIFYING_TAG
    Identifier = HashingIdentifier
    ip: str = '0.0.0.0'

    # Logger settings: disable pynetdicom logger and set log level
    #disable_pynetdicom_logger = True
    pynetdicom_logger_config = LoggerConfig(
      log_output = "/raid/pe2i/pynetdicom.log",
      log_level = logging.CRITICAL
    )
    log_level: int = logging.INFO
    log_output = "/raid/pe2i/pe2i.log"

    error_on_rejected_dataset = False

    # Blueprint for handling unhandled errors
    #unhandled_error_blueprint = error_blueprint

    known_endpoints = {
        BISPEBJERG_SCANNER_1.ae_title : BISPEBJERG_SCANNER_1,
        BISPEBJERG_SCANNER_2.ae_title : BISPEBJERG_SCANNER_2,
        BISPEBJERG_SCANNER_3.ae_title : BISPEBJERG_SCANNER_3,
        BISPEBJERG_PET_ARCHIVE.ae_title : BISPEBJERG_PET_ARCHIVE,
        BISPEBJERG_PROD_ARCHIVE.ae_title : BISPEBJERG_PROD_ARCHIVE
    }

    # Input types for the pipeline
    input = {
        'anatomical': MyCTInput | MyMRInput | MyEnhancedMRInput,
        'PET': MyPETInput
    }

    # Endpoint for output
    class Processor(AbstractProcessor):
      def process(self, input_data: InputContainer):
        """
        Processes the input data, converts DICOM to NIfTI, performs necessary operations,
        and generates a report.

        Parameters:
        -----------
        input_data: InputContainer
            Container holding the input data for PET and CT.

        Returns:
        --------
        DicomOutput:
            The generated report in DICOM format.
        """
        identifier = HashingIdentifier(identifier=PATIENT_IDENTIFYING_TAG)


        # Extract PET and CT data from input
        ref_pet_dicom = input_data.datasets['PET'][0]
        ref_pet_dicoms = input_data.datasets['PET']
        ref_anatomical_dicom = input_data.datasets['anatomical'][0]
        pet = input_data['PET'] # NIfTI PET data
        anatomical_nifti, inputContainer = input_data['anatomical'] # NIfTI CT or DD data and input class
        nib.save(pet, env.get_patient_work_directory(identifier(ref_pet_dicom)) / "pet.nii.gz")
        # Reference DICOM datasets

        # Get CT series description (metadata)
        anatomical_desc = ref_anatomical_dicom.SeriesDescription
        # this is added for validation
        # with open("/home/zuza/validation/pt_processed.txt", "a") as file:
        #     file.write('\n' + pt_id)

        # Perform preprocessing steps on PET and CT/DD data:
        # Swap dimensions for PET and CT/DD (function defined in node_functions)
        pet_swap_path = node_functions.swap_dims(self, pet, 'PET')
        if isinstance(inputContainer, MyMRInput) or isinstance(inputContainer, MyEnhancedMRInput):
            dd_swap_path = node_functions.swap_dims(self, anatomical_nifti, 'DD')
            anatomical_swap_path = node_functions.convert_LAC_to_HU(self, dd_swap_path) # converting Linear Attenuation Coefficient units to Hounsefield Units
            MR_flag = True # MR flag for report settings
        else:
            anatomical_swap_path = node_functions.swap_dims(self, anatomical_nifti, 'CT')
            MR_flag = False# MR flag for report settings

        # Skull stripping on CT data
        anatomical_bet_path = node_functions.run_skullstripping(self, anatomical_swap_path)

        # Resampling PET, CT, and skull-stripped CT images to the same resolution
        # pet_resampled_path, anatomical_resampled_path, anatomical_bet_resampled_path, trans_pet, trans_anatomical = node_functions.resampling(
        #     self, pet_swap_path, anatomical_swap_path, anatomical_bet_path
        # )
        pet_resampled_path, anatomical_resampled_path, anatomical_bet_resampled_path = node_functions.registration_ants(
          self, pet_swap_path, anatomical_swap_path, anatomical_bet_path
        )
        # Further processing of CT data (e.g., preprocessing)
        anatomical_bet_preproc_path = node_functions.process_anatomical(self, anatomical_bet_resampled_path)

        # Masking cerebellum cortex in CT data
        cerebellum_path = node_functions.cerebellum_mask(self, anatomical_bet_preproc_path)

        # Get prediction data and statistics based on PET and CT data
        # prediction_data = prediction_node.get_predition(self.logger, anatomical_bet_preproc_path, pet_resampled_path)
        prediction_data = node_functions.get_predition(self.logger, anatomical_bet_preproc_path, pet_resampled_path)
        pet_normalized_data, cerebellum_mask_data, patient_values, cerebellum_median = node_functions.get_statistics(
            self.logger, pet_resampled_path, cerebellum_path, prediction_data
        )

        # Generate the report
        report = node_functions.generate_report(
        # report = report_node.generate_report(
            self, ref_pet_dicom, anatomical_desc, pet_normalized_data, anatomical_resampled_path,
            prediction_data, cerebellum_mask_data, patient_values, MR_flag
        )

        # Normalize PET data based on cerebellum median and create a new NIfTI image
        pet_sbr_data = pet.get_fdata() / cerebellum_median - 1
        pet_normalized_org = nib.Nifti1Image(pet_sbr_data, pet.affine)

        # DICOM PART
        time_now = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
        modality_name = f"PET PE2I SBR {time_now}"
        self.logger.info(len(ref_pet_dicoms))
        if not isinstance(ref_pet_dicoms, list):
            ref_pet_dicoms = [ref_pet_dicoms]
        series_number = str(random.randint(5000,100000))
        pet_dcm = node_functions.get_pet_dicom(self, pet_normalized_org, ref_pet_dicoms, modality_name, int(series_number)+1)
        # pet_dcm = node_functions.nifti_to_pet_dicom(self, pet_normalized_swapped, ref_pet_dicoms, modality_name)
        # file_path = '/home/zuza/validation/' + str(pt_id) +'.json'
        # with open(file_path, 'w') as json_file:
        #     json.dump(patient_values, json_file, indent=4)

         # Extract keys from the patient_values dictionary to add them to the DICOM report
        keys = list(patient_values.keys())

        # Define the report name and create a blueprint for encoding the DICOM report
        report_name = f"PE2I Report V2.0 {time_now}"
        blueprint= Blueprint(SECONDARY_IMAGE_REPORT_BLUEPRINT)

        # Populate the blueprint with relevant DICOM tags and values
        blueprint[0x0008_0021] = CopyElement(0x0008_0021) # Series Date
        blueprint[0x0008_0023] = FunctionalElement(0x00080023, 'DA', get_today) # Content Date
        blueprint[0x0008_0031] = CopyElement(0x0008_0031) # Series Time
        blueprint[0x0008_0033] = FunctionalElement(0x00080033, 'TM', get_time) # Content Time
        blueprint[0x0008_1010] = StaticElement(0x0008_1010, 'SH', AE_TITLE) # Station Name
        blueprint[0x0008_103E] = StaticElement(0x0008_103E, 'LO', report_name) # Series Description
        blueprint[0x0010_0010] = CopyElement(0x0010_0010) # Patient's Name
        blueprint[0x0020_0011] = StaticElement(0x0020_0011, 'IS', series_number) # Series Number

        # Add calculated patient values to the blueprint for DICOM output
        for i in range(len(keys)):
            key = keys[i]
            blueprint[0x3003_0101 + i] = StaticElement(
                0x3003_0101 + i,
                'FL',
                np.round(patient_values[key], 2),
                name=f"{key} [SBR]" if i < 14 else f"{key}"
          )



        self.dicom_factory = DicomFactory()

        # Encode the report as a PDF
        try:
          encoded_report = self.dicom_factory.encode_pdf(report, [ref_pet_dicom], blueprint)
        except Exception as E:
          tex_file_path = env.OUTPUT_PATH / identifier(ref_pet_dicom) / "doc.tex"

          if tex_file_path.exists():
            shutil.copy(tex_file_path,"/tmp")
            self.logger.info(f"{tex_file_path} copied to tmp")
          else:
            self.logger.info(f"{tex_file_path} doesn't exists!")

          raise E

        # Ensure that all encoded report instances have matching series time
        if encoded_report[0].SeriesTime != encoded_report[1].SeriesTime:
            for i in range(1, len(encoded_report)):
                encoded_report[i].SeriesTime = encoded_report[0].SeriesTime

        destination = dataset_destination(ref_pet_dicoms)

        self.logger.info(f"Sending to {destination.name}")

        # Return the file output containing the generated report
        if destination == Destination.Bispebjerg:
            # return DicomOutput([(BISPEBJERG_PROD_ARCHIVE, encoded_report)], self.ae_title)
            return DicomOutput([(BISPEBJERG_PROD_ARCHIVE, encoded_report),
                                (BISPEBJERG_PROD_ARCHIVE, pet_dcm)],
                                AE_TITLE)
        elif destination == Destination.Aarhus:
           return DicomOutput([
                (AARHUS_ARCHIVE, encoded_report),
                (AARHUS_ARCHIVE, pet_dcm)
           ], AE_TITLE)
        elif destination == Destination.NordJylland:
            return DicomOutput([(NORD_JYLLAND_ARCHIVE, encoded_report), (NORD_JYLLAND_ARCHIVE, pet_dcm)], AE_TITLE)
        elif destination == Destination.RegionSyd:
            return DicomOutput([
              (REGION_SYD_ARCHIVE, encoded_report),
              (REGION_SYD_ARCHIVE, pet_dcm)
            ], AE_TITLE)

        return DicomOutput([
                 (endpoint, encoded_report),
                 (PET_ARCHIVE, encoded_report),
                 (DICOM_ROUTER, encoded_report),
                 (endpoint, pet_dcm),
                 (PET_ARCHIVE, pet_dcm),
                 (DICOM_ROUTER, pet_dcm)
                 ], AE_TITLE)

# Entry point for running the node
if __name__ == "__main__":
   node = Pe2iPetCtNode()
   node.logger.info(logging.getLogger("pynetdicom").handlers)
   node.open()
