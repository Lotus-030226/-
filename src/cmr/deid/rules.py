"""Holds de-identification rules, patterns, and checklists."""
from __future__ import annotations

from datetime import date
import re

TOKEN_PREFIXES: dict[str, str] = {
    "name": "NM",
    "id": "ID",
    "mrn": "ID",
    "patient": "ID",
    "taiwan_id": "TW",
    "phone": "PH",
    "email": "EM",
    "url": "UR",
    "ip": "IP",
    "date": "DT",
    "study": "ST",
    "series": "SE",
    "file": "FL",
    "dir": "DR",
    "org": "OR",
    "text": "TX",
}

_PREFIX_GROUP = "|".join(sorted(set(TOKEN_PREFIXES.values()) | {"PT"}))

# Matches generated de-identification tokens and output DICOM file names.
# No leading boundary: a token can follow a letter, as in "A" + token after a digit run.
SAFE_TOKEN_RE = re.compile(
    rf"(?:(?:{_PREFIX_GROUP})_[0-9a-f]{{12}}|IM-[0-9a-f]{{12}}-\d+(?:_\d+)?(?:\.dcm)?)(?![A-Za-z0-9_])"
)
TOKEN_FULL_RE = re.compile(rf"^(?:{_PREFIX_GROUP})_[0-9a-f]{{12}}$")

# Taiwan national ID and new resident certificate letter weights.
TAIWAN_ID_LETTER_MAP: dict[str, int] = {
    "A": 10, "B": 11, "C": 12, "D": 13, "E": 14, "F": 15, "G": 16, "H": 17,
    "I": 34, "J": 18, "K": 19, "L": 20, "M": 21, "N": 22, "O": 35, "P": 23,
    "Q": 24, "R": 25, "S": 26, "T": 27, "U": 28, "V": 29, "W": 32, "X": 30,
    "Y": 31, "Z": 33,
}
_TAIWAN_ID_WEIGHTS = (1, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1)

TAIWAN_ID_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][1289]\d{8}(?![A-Za-z0-9])", re.IGNORECASE)

URL_RE = re.compile(
    r"(?:(?:https?|ftp)://[^\s<>\"'\]\),;]+|"
    r"(?<![A-Za-z0-9@./])www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s<>\"'\]\),;]*)?)",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

PHONE_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_+])\+\d{1,3}[-\s]?(?:\(\d{1,4}\)|\d{1,4})(?:[-\s]?\d{2,4}){2,4}(?!\d)|"
    r"(?<![\d.])09\d{2}[-\s.]?\d{3}[-\s.]?\d{3}(?![\d]|\.\d)|"
    # Taiwan mobile with the country code but without "+", for example 886-912-345-678.
    r"(?<![\d.])886[-\s.]?9\d{2}[-\s.]?\d{3}[-\s.]?\d{3}(?![\d]|\.\d)|"
    r"(?<!\d)(?:\(0[2-8]\d?\)[-\s]?|0[2-8]\d?[-\s])\d{3,4}[-\s]?\d{3,4}(?!\d)"
    r")"
)

IP_RE = re.compile(
    r"(?:"
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])|"
    r"(?<![0-9a-fA-F:])(?:(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}|"
    r"(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{0,4}|"
    r"::(?:[0-9a-fA-F]{1,4}:){0,5}[0-9a-fA-F]{1,4})(?![0-9a-fA-F:])"
    r")"
)

_MONTH = (
    r"(?i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?![A-Za-z])"
)

DATE_RE = re.compile(
    r"(?:"
    r"民國\s*\d{2,3}\s*年\s*(?:0?[1-9]|1[0-2])\s*月\s*(?:0?[1-9]|[12]\d|3[01])\s*[日號]?|"
    # Taiwan year without "民國", for example 112年3月4日 (the 日 is required).
    r"(?<!\d)\d{2,3}\s*年\s*(?:0?[1-9]|1[0-2])\s*月\s*(?:0?[1-9]|[12]\d|3[01])\s*[日號]|"
    r"(?<!\d)(?:19|20)\d{2}\s*年\s*(?:0?[1-9]|1[0-2])\s*月\s*(?:0?[1-9]|[12]\d|3[01])\s*[日號]?|"
    r"(?<!\d)(?:19|20)\d{2}-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12]\d|3[01])(?!\d)|"
    r"(?<!\d)(?:19|20)\d{2}/(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])(?!\d)|"
    r"(?<!\d)(?:(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])|"
    r"(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2]))/(?:19|20)\d{2}(?!\d)|"
    r"(?<!\d)(?:0?[1-9]\d|1[0-2]\d)[/-](?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])(?!\d)|"
    r"(?<!\d)(?:0[1-9]\d|1[0-2]\d)\.(?:0[1-9]|1[0-2])\.(?:0[1-9]|[12]\d|3[01])(?!\d)|"
    # Minguo dotted form without zero padding, for example 112.3.4.
    r"(?<![\d.])(?:[1-9]\d|1[0-2]\d)\.(?:0?[1-9]|1[0-2])\.(?:0?[1-9]|[12]\d|3[01])(?!\d|\.\d)|"
    # Day first with dots, for example 04.03.2023.
    r"(?<![\d.])(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:19|20)\d{2}(?!\d|\.\d)|"
    # Two-digit year with slashes, for example 3/4/23.
    r"(?<![\d/])(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|[12]\d|3[01])/\d{2}(?![\d/])|"
    # Dotted Western form, for example 2023.03.04.
    r"(?<![\d.])(?:19|20)\d{2}\.(?:0?[1-9]|1[0-2])\.(?:0?[1-9]|[12]\d|3[01])(?![\d]|\.\d)|"
    # Compact form YYYYMMDD. The validator accepts only real calendar dates.
    r"(?<![\d.])(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d|\.\d)|"
    # English month names: "March 4, 2023", "Mar 4 2023".
    rf"(?<![A-Za-z]){_MONTH}\.?\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}(?!\d)|"
    # English month names: "4 March 2023", "04-Mar-2023".
    rf"(?<!\d)(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[\s-]+{_MONTH}\.?[\s,-]+(?:19|20)\d{{2}}(?!\d)"
    r")"
)

_COMPACT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def is_plausible_date(candidate: str) -> bool:
    """Returns False only for a compact YYYYMMDD value that is not a real date."""
    match = _COMPACT_DATE_RE.fullmatch(candidate.strip())
    if not match:
        return True
    try:
        date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return False
    return True

# Six or more consecutive digits that are not part of a decimal number.
# A full stop after the digits is a sentence end, not a decimal point.
MRN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{6,}(?!\d|\.\d)")

# Identifier labels. The full value after the label becomes one token.
# Chinese labels and MRN accept a space as separator; "ID" needs a colon.
ID_LABEL_RE = re.compile(
    r"((?:(?:病歷號碼?|病人編號|身[分份]證(?:字號)?|(?<![A-Za-z])(?:MRN|Chart\s*No\.?))\s*[:：=#]?\s*)|"
    r"(?:(?<![A-Za-z])(?:Patient\s*ID|ID)\s*[:：=#]\s*))"
    r"((?=[A-Za-z0-9\-_/]*\d)[A-Za-z0-9][A-Za-z0-9\-_/]*)",
    re.IGNORECASE,
)

FIELD_LABEL_RE = re.compile(
    r"((?:病人姓名|病患姓名|患者姓名|聯絡人姓名|主治醫師|醫師|姓名|病人|病患|患者|聯絡人|住址|地址|"
    r"(?<![A-Za-z])Patient\s+Name|(?<![A-Za-z])Name|(?<![A-Za-z])Patient|"
    r"(?<![A-Za-z])Physician|(?<![A-Za-z])Doctor|(?<![A-Za-z])Address)"
    r"\s*[:：=]\s*)"
    r"([^\r\n,;|\"'\t\(\（\[\【<>，、；。]+)",
    re.IGNORECASE,
)

# Stops label capture if another known field label starts on the same line.
# The next label ends a label value. Known Chinese labels need no space before
# them. Any other label needs a space (or "|") before it: 1 to 6 CJK characters,
# a known English multi-word label, or one English word, then [:：=].
# The earliest match wins, so "Jane Sample Age: 45" ends before "Age".
NEXT_LABEL_SPLIT_RE = re.compile(
    r"\s*(?:病人姓名|病患姓名|患者姓名|聯絡人姓名|姓名|病人編號|病人|病患|患者|聯絡人|聯絡電話|電話|手機|"
    r"電子郵件|信箱|住址|地址|病歷號碼?|身[分份]證(?:字號)?|出生日期|檢查日期|日期|生日|性別|年齡|"
    r"主治醫師|醫師|科別|床號)\s*[:：=]|"
    r"[\s|]+[\u3400-\u9fff]{1,6}\s*[:：=]|"
    r"[\s|]+(?:Patient\s+Name|Patient\s*ID|Chart\s*No\.?|Date\s+of\s+Birth|Phone\s+Number|"
    r"Medical\s+Record\s+(?:Number|No\.?)|Home\s+Address|Referring\s+Physician)\s*[:：=]|"
    r"[\s|]+[A-Za-z][A-Za-z.]*\s*[:：=]",
    re.IGNORECASE,
)

# Labels whose value is an address, not a name.
ADDRESS_LABELS: frozenset[str] = frozenset({"住址", "地址", "address"})

PERSONAL_FIELD_KINDS: dict[str, str] = {
    "name": "name",
    "full_name": "name",
    "patient_name": "name",
    "patient": "name",
    "contact": "name",
    "contact_name": "name",
    "first_name": "name",
    "last_name": "name",
    "given_name": "name",
    "family_name": "name",
    "physician": "name",
    "doctor": "name",
    "operator": "name",
    "姓名": "name",
    "病人": "name",
    "病人姓名": "name",
    "病患": "name",
    "患者": "name",
    "病患姓名": "name",
    "患者姓名": "name",
    "聯絡人": "name",
    "聯絡人姓名": "name",
    "醫師": "name",
    "patient_id": "id",
    "mrn": "id",
    "medical_record_number": "id",
    "chart_no": "id",
    "chart_number": "id",
    "accession": "id",
    "accession_number": "id",
    "subject_id": "id",
    "病歷號": "id",
    "病歷號碼": "id",
    "病人編號": "id",
    "national_id": "taiwan_id",
    "taiwan_id": "taiwan_id",
    "id_number": "taiwan_id",
    "roc_id": "taiwan_id",
    "ssn": "taiwan_id",
    "身分證": "taiwan_id",
    "身分證字號": "taiwan_id",
    "身份證": "taiwan_id",
    "身份證字號": "taiwan_id",
    "phone": "phone",
    "phone_number": "phone",
    "tel": "phone",
    "telephone": "phone",
    "mobile": "phone",
    "cell": "phone",
    "電話": "phone",
    "手機": "phone",
    "聯絡電話": "phone",
    "email": "email",
    "e_mail": "email",
    "email_address": "email",
    "mail": "email",
    "信箱": "email",
    "電子郵件": "email",
    "dob": "date",
    "birth_date": "date",
    "birthdate": "date",
    "date_of_birth": "date",
    "birthday": "date",
    "study_date": "date",
    "exam_date": "date",
    "visit_date": "date",
    "date": "date",
    "生日": "date",
    "出生日期": "date",
    "檢查日期": "date",
    "日期": "date",
    "address": "text",
    "home_address": "text",
    "street": "text",
    "addr": "text",
    "地址": "text",
    "住址": "text",
}

# DICOM Basic Application Level Confidentiality Profile removal checklist.
DICOM_REMOVE_KEYWORDS: frozenset[str] = frozenset({
    # Patient identity and demographics.
    "IssuerOfPatientID",
    "IssuerOfPatientIDQualifiersSequence",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientBirthName",
    "PatientMotherBirthName",
    "PatientSexNeutered",
    "PatientInsurancePlanCodeSequence",
    "PatientPrimaryLanguageCodeSequence",
    "OtherPatientIDs",
    "OtherPatientNames",
    "OtherPatientIDsSequence",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientTelecomInformation",
    "CountryOfResidence",
    "RegionOfResidence",
    "MilitaryRank",
    "BranchOfService",
    "MedicalRecordLocator",
    "MedicalAlerts",
    "Allergies",
    "EthnicGroup",
    "Occupation",
    "AdditionalPatientHistory",
    "PatientComments",
    "PatientReligiousPreference",
    "CurrentPatientLocation",
    "PatientInstitutionResidence",
    "PatientState",
    "PregnancyStatus",
    "SmokingStatus",
    "SpecialNeeds",
    "ResponsiblePerson",
    "ResponsiblePersonRole",
    "ResponsibleOrganization",
    # Institution, department, station, and device identifiers.
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionCodeSequence",
    "InstitutionalDepartmentName",
    "InstitutionalDepartmentTypeCodeSequence",
    "StationName",
    "DeviceSerialNumber",
    "DeviceUID",
    "GantryID",
    "PlateID",
    "CassetteID",
    "DetectorID",
    "GeneratorID",
    "UniqueDeviceIdentifier",
    # Physicians, operators, and reviewers.
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "ReferringPhysicianIdentificationSequence",
    "ConsultingPhysicianName",
    "ConsultingPhysicianIdentificationSequence",
    "PhysiciansOfRecord",
    "PhysiciansOfRecordIdentificationSequence",
    "PerformingPhysicianName",
    "PerformingPhysicianIdentificationSequence",
    "NameOfPhysiciansReadingStudy",
    "PhysiciansReadingStudyIdentificationSequence",
    "OperatorsName",
    "OperatorIdentificationSequence",
    "RequestingPhysician",
    "RequestingService",
    "ScheduledPerformingPhysicianName",
    "VerifyingObserverName",
    "VerifyingObserverSequence",
    "VerifyingOrganization",
    "ReviewerName",
    "PersonName",
    "PersonAddress",
    "PersonTelephoneNumbers",
    "PersonTelecomInformation",
    "PersonIdentificationCodeSequence",
    "ContentCreatorName",
    "ContentCreatorIdentificationCodeSequence",
    "AuthorObserverSequence",
    "ParticipantSequence",
    "CustodialOrganizationSequence",
    # Accession, study, series IDs, and free-text descriptions.
    "AccessionNumber",
    "IssuerOfAccessionNumberSequence",
    "StudyDescription",
    "SeriesDescription",
    "ProtocolName",
    "RequestedProcedureDescription",
    "RequestedProcedureID",
    "RequestedProcedureComments",
    "ReasonForStudy",
    "ReasonForTheRequestedProcedure",
    "ReasonForPerformedProcedureCodeSequence",
    "ScheduledProcedureStepDescription",
    "ScheduledProcedureStepID",
    "ScheduledProcedureStepLocation",
    "ScheduledStationAETitle",
    "ScheduledStationName",
    "PerformedProcedureStepDescription",
    "PerformedProcedureStepID",
    "PerformedLocation",
    "PerformedStationAETitle",
    "PerformedStationName",
    "AdmissionID",
    "IssuerOfAdmissionID",
    "IssuerOfAdmissionIDSequence",
    "ServiceEpisodeID",
    "ServiceEpisodeDescription",
    "FillerOrderNumberImagingServiceRequest",
    "PlacerOrderNumberImagingServiceRequest",
    "OrderEnteredBy",
    "OrderEntererLocation",
    "OrderCallbackPhoneNumber",
    "OrderCallbackTelecomInformation",
    "DerivationDescription",
    "AcquisitionDeviceProcessingDescription",
    "AcquisitionProtocolDescription",
    "AcquisitionComments",
    "ImageComments",
    "StudyComments",
    "VisitComments",
    "TextComments",
    "IdentifyingComments",
    "Arbitrary",
    "RequestAttributesSequence",
    "OriginalAttributesSequence",
    "ModifiedAttributesSequence",
    "ClinicalTrialSponsorName",
    "ClinicalTrialProtocolID",
    "ClinicalTrialProtocolName",
    "ClinicalTrialSiteID",
    "ClinicalTrialSiteName",
    "ClinicalTrialSubjectID",
    "ClinicalTrialSubjectReadingID",
    "ClinicalTrialTimePointID",
    "ClinicalTrialTimePointDescription",
    "ClinicalTrialCoordinatingCenterName",
    "StorageMediaFileSetID",
    # PS3.15 Table E.1-1 items that the allow list also removes.
    "AdmittingDiagnosesDescription",
    "AdmittingDiagnosesCodeSequence",
    "PatientWeight",
    "PatientSize",
    "PatientSizeCodeSequence",
    "IconImageSequence",
    "ContentSequence",
    "PatientBodyMassIndex",
    "MeasuredAPDimension",
    "MeasuredLateralDimension",
    "FileSetID",
    "SelectorCSValue",
    "SelectorISValue",
    "SelectorDSValue",
})

# Allows list (PS3.15 Basic Application Level Confidentiality Profile).
# Text VR values stay only when the keyword is on this list.
DICOM_TEXT_VRS: frozenset[str] = frozenset({"AE", "LO", "LT", "SH", "ST", "UC", "UR", "UT"})
DICOM_BINARY_VRS: frozenset[str] = frozenset({"OB", "OD", "OF", "OL", "OV", "OW"})

DICOM_KEEP_TEXT_KEYWORDS: frozenset[str] = frozenset({
    "Manufacturer",
    "ManufacturerModelName",
    "DeidentificationMethod",
    "CodeValue",
    "CodingSchemeDesignator",
    "CodingSchemeVersion",
    "CodeMeaning",
    "SequenceName",
    "PulseSequenceName",
    "WindowCenterWidthExplanation",
    "RescaleType",
    "LUTExplanation",
    "StackID",
    "DimensionDescriptionLabel",
})

# Standard code values can look like an identifier (a long digit run).
# They stay unflagged only with a standard coding scheme and the code shape of that scheme.
# CodeMeaning and all other text get the full scan.
DICOM_STANDARD_CODE_SHAPES: dict[str, re.Pattern[str]] = {
    "DCM": re.compile(r"^\d{5,6}$"),
    "SCT": re.compile(r"^\d{6,18}$"),
    "SRT": re.compile(r"^(?:[A-Z]-[0-9A-F]{4,5}|\d{6,18})$"),
    "LN": re.compile(r"^\d{1,7}-\d$"),
}

# Groups with patient, request, and selector data. Only these keywords stay there.
DICOM_NON_IMAGE_GROUPS: frozenset[int] = frozenset({
    0x0004, 0x0010, 0x0012, 0x0032, 0x0038, 0x0040, 0x0072,
})
DICOM_NON_IMAGE_GROUP_KEEP_KEYWORDS: frozenset[str] = frozenset({
    "PatientName",
    "PatientID",
    "PatientSex",
    "PatientAge",
    "PatientIdentityRemoved",
    "DeidentificationMethod",
    "DeidentificationMethodCodeSequence",
    "RealWorldValueMappingSequence",
    "MeasurementUnitsCodeSequence",
    "RealWorldValueFirstValueMapped",
    "RealWorldValueLastValueMapped",
    "RealWorldValueIntercept",
    "RealWorldValueSlope",
    "DoubleFloatRealWorldValueFirstValueMapped",
    "DoubleFloatRealWorldValueLastValueMapped",
})

# VRs that hold the same kind of value. A file VR outside the group of the
# dictionary VR is a mismatch, and the element is removed.
DICOM_VR_COMPAT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"IS", "DS"}),
    frozenset({"US", "SS", "UL", "SL", "UV", "SV"}),
    frozenset({"FL", "FD"}),
    frozenset({"OB", "OW", "OD", "OF", "OL", "OV"}),
    frozenset({"LO", "SH", "LT", "ST", "UT", "UC"}),
)

# Storage SOP classes with pixel data: 1.2.840.10008.5.1.4.1.1.<component>...
DICOM_IMAGE_SOP_COMPONENTS: frozenset[str] = frozenset({
    "1", "2", "3", "4", "6", "7", "12", "13", "20", "30", "77", "128", "130",
})
DICOM_STORAGE_SOP_PREFIX = "1.2.840.10008.5.1.4.1.1."

# Binary VR values stay only when the keyword is on this list.
DICOM_KEEP_BINARY_KEYWORDS: frozenset[str] = frozenset({
    "PixelData",
    "FloatPixelData",
    "DoubleFloatPixelData",
    "RedPaletteColorLookupTableData",
    "GreenPaletteColorLookupTableData",
    "BluePaletteColorLookupTableData",
    "AlphaPaletteColorLookupTableData",
    "LUTData",
})

# Sequences stay only when the keyword is on this list. Their items get the same scrub.
DICOM_KEEP_SEQUENCE_KEYWORDS: frozenset[str] = frozenset({
    "DeidentificationMethodCodeSequence",
    "ReferencedStudySequence",
    "ReferencedSeriesSequence",
    "ReferencedImageSequence",
    "SourceImageSequence",
    "ReferencedInstanceSequence",
    "DerivationCodeSequence",
    "PurposeOfReferenceCodeSequence",
    "AnatomicRegionSequence",
    "AnatomicRegionModifierSequence",
    "PrimaryAnatomicStructureSequence",
    "SharedFunctionalGroupsSequence",
    "PerFrameFunctionalGroupsSequence",
    "PixelMeasuresSequence",
    "PlanePositionSequence",
    "PlaneOrientationSequence",
    "FrameContentSequence",
    "CardiacSynchronizationSequence",
    "MRTimingAndRelatedParametersSequence",
    "MREchoSequence",
    "MRImagingModifierSequence",
    "MRFOVGeometrySequence",
    "MRModifierSequence",
    "MRAveragesSequence",
    "MRImageFrameTypeSequence",
    "FrameVOILUTSequence",
    "PixelValueTransformationSequence",
    "RealWorldValueMappingSequence",
    "MeasurementUnitsCodeSequence",
    "ModalityLUTSequence",
    "VOILUTSequence",
    "DimensionIndexSequence",
    "DimensionOrganizationSequence",
    "FrameAnatomySequence",
})

# File meta elements that stay. All other file meta elements are removed.
DICOM_FILE_META_KEEP_KEYWORDS: frozenset[str] = frozenset({
    "FileMetaInformationGroupLength",
    "FileMetaInformationVersion",
    "MediaStorageSOPClassUID",
    "MediaStorageSOPInstanceUID",
    "TransferSyntaxUID",
    "ImplementationClassUID",
    "ImplementationVersionName",
})

DICOM_UID_KEEP_KEYWORDS: frozenset[str] = frozenset({
    "SOPClassUID",
    "MediaStorageSOPClassUID",
    "TransferSyntaxUID",
    "ReferencedSOPClassUID",
    "RelatedGeneralSOPClassUID",
    "CodingSchemeUID",
    "ImplementationClassUID",
})

DICOM_STANDARD_UID_PREFIX = "1.2.840.10008."

# Kept UI values must be standard UIDs: digits and dots, with one of these roots.
# Other values are mapped to the local 2.25 root.
DICOM_UID_SYNTAX_RE = re.compile(r"^\d+(?:\.\d+)*$")
DICOM_KEPT_UID_ROOTS: tuple[str, ...] = (DICOM_STANDARD_UID_PREFIX, "2.25.")
# HL7 root for coding schemes such as SNOMED CT and LOINC.
DICOM_CODING_SCHEME_UID_ROOTS: tuple[str, ...] = DICOM_KEPT_UID_ROOTS + ("2.16.840.1.113883.",)
DICOM_SECONDARY_CAPTURE_UID_PREFIX = "1.2.840.10008.5.1.4.1.1.7"
DICOM_PIXEL_TEXT_MODALITIES: frozenset[str] = frozenset({"SC", "US"})
DICOM_VALID_SEX_VALUES: frozenset[str] = frozenset({"M", "F", "O", ""})
DICOM_AGE_BUCKET_RE = re.compile(r"^\d{2}0Y$")

DICOM_REVIEW_PIXEL_TEXT = "needs review: pixel text possible"
DICOM_REVIEW_PIXEL_BITS = "needs review: pixel bits outside BitsStored"
IMAGE_REVIEW_PIXEL_TEXT = "pixel text not checked"
SECOND_SCAN_HIT_REASON = "second scan hit"

TEXT_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".log"})
TABLE_EXTENSIONS: frozenset[str] = frozenset({".csv", ".tsv"})
JSON_EXTENSIONS: frozenset[str] = frozenset({".json"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff"})
DICOM_EXTENSIONS: frozenset[str] = frozenset({".dcm", ".dicom"})


def is_token(value: str) -> bool:
    """Returns True when value is already a generated de-identification token."""
    return bool(TOKEN_FULL_RE.fullmatch(value.strip()))


def is_valid_taiwan_id(candidate: str) -> bool:
    """Validates a Taiwan national ID or resident certificate number by checksum."""
    text = candidate.strip().upper()
    if len(text) != 10 or text[0] not in TAIWAN_ID_LETTER_MAP:
        return False
    if text[1] not in ("1", "2", "8", "9") or not text[1:].isdigit():
        return False
    code = TAIWAN_ID_LETTER_MAP[text[0]]
    digits = [code // 10, code % 10] + [int(ch) for ch in text[1:]]
    total = sum(d * w for d, w in zip(digits, _TAIWAN_ID_WEIGHTS))
    return total % 10 == 0


# Field name parts that make a column or key personal, also inside longer names
# such as "pt_name" or "病患姓名". Checked in this order.
_PERSONAL_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("身分證", "taiwan_id"),
    ("身份證", "taiwan_id"),
    ("病歷號", "id"),
    ("病人編號", "id"),
    ("姓名", "name"),
    ("名字", "name"),
    ("醫師", "name"),
    ("病歷", "id"),
    ("電話", "phone"),
    ("手機", "phone"),
    ("信箱", "email"),
    ("郵件", "email"),
    ("住址", "text"),
    ("地址", "text"),
    ("生日", "date"),
    ("出生", "date"),
)
_PERSONAL_WORDS: dict[str, str] = {
    "name": "name",
    "surname": "name",
    "firstname": "name",
    "lastname": "name",
    "mrn": "id",
    "chart": "id",
    "ssn": "taiwan_id",
    "phone": "phone",
    "tel": "phone",
    "mobile": "phone",
    "email": "email",
    "mail": "email",
    "dob": "date",
    "birth": "date",
    "birthday": "date",
    "address": "text",
    "addr": "text",
    "street": "text",
    "physician": "name",
    "doctor": "name",
    "telephone": "phone",
}
# Compact suffixes (lower case, no "_", "-", or spaces) for headers such as
# "PATIENTNAME", "fullname", "patientid", "referringPhysician".
_COMPACT_NAME_SUFFIXES: tuple[str, ...] = ("name", "physician", "doctor")
_COMPACT_ID_PREFIXES: tuple[str, ...] = ("patient", "pt", "subject", "person", "chart", "medicalrecord")
# Lists Chinese words before 名稱 that make it a technical name (drug, exam, series, file).
_TECHNICAL_CJK_WORDS: tuple[str, ...] = ("藥", "檢查", "序列", "檔案", "設備", "項目", "系列", "儀器")
# Words before "name" that make it a technical name, not a person name.
_TECHNICAL_NAME_WORDS: frozenset[str] = frozenset({
    "file", "series", "study", "protocol", "sequence", "model", "device", "drug",
    "test", "product", "software", "column", "field", "variable", "host", "station",
    "image", "scan", "scanner", "coil", "institution", "manufacturer", "folder", "dir",
})


def classify_personal_field(field_name: str) -> str | None:
    """Returns a token kind if field_name is a personal data column or key."""
    # Splits camelCase such as PatientID before lowercasing.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", field_name.strip())
    cleaned = re.sub(r"[\s\-.]+", "_", spaced.lower()).strip("_")
    exact = PERSONAL_FIELD_KINDS.get(cleaned)
    if exact is not None:
        return exact
    if cleaned.startswith("n_"):
        # Counts keys in report.json ("n_name", "n_patient_id") hold numbers only.
        return None
    for part, kind in _PERSONAL_SUBSTRINGS:
        if part in cleaned:
            return kind
    words = [w for w in cleaned.split("_") if w]
    for idx, word in enumerate(words):
        kind = _PERSONAL_WORDS.get(word)
        if kind is None:
            continue
        if kind == "name" and idx > 0 and words[idx - 1] in _TECHNICAL_NAME_WORDS:
            continue
        return kind
    if "id" in words and any(w in ("patient", "pt", "subject", "national", "person") for w in words):
        return "taiwan_id" if "national" in words else "id"
    if "名稱" in cleaned and not any(word in cleaned for word in _TECHNICAL_CJK_WORDS):
        return "name"
    compact = re.sub(r"[_\-\s]+", "", cleaned)
    for suffix in _COMPACT_NAME_SUFFIXES:
        if compact.endswith(suffix):
            prefix = compact[: -len(suffix)]
            if not any(prefix.endswith(word) for word in _TECHNICAL_NAME_WORDS):
                return "name"
    if compact.endswith("id") and compact[:-2] in _COMPACT_ID_PREFIXES:
        return "id"
    if compact.endswith(("telephone", "telephoneno", "phoneno", "phonenumber", "mobile", "tel", "telno")):
        return "phone"
    return None


def protected_token_spans(text: str) -> list[tuple[int, int]]:
    """Returns spans of existing de-identification tokens in text."""
    return [(m.start(), m.end()) for m in SAFE_TOKEN_RE.finditer(text)]


def inside_any(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    """Returns True if span is fully inside one interval in spans."""
    start, end = span
    return any(other_start <= start and end <= other_end for other_start, other_end in spans)


def overlaps_any(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    """Returns True if span overlaps any interval in spans."""
    start, end = span
    for other_start, other_end in spans:
        if start < other_end and end > other_start:
            return True
    return False
