import argparse
import os
import pickle
import sys

import pandas as pd
import torch
from utils import dataset_utils, outlier_detection, training

from models import RVAE, VRNN, TrAISformer


def PadSequence(batch):
    """
    Pad sequences in a batch to the same length for variable-length sequences.

    Args:
        batch: List of tuples containing (mmsis, timestamps, labels, known_labels, lengths, inputs, targets, reversed_inputs)

    Returns:
        Padded tensors for each component
    """
    mmsis = [x[0] for x in batch]
    timestamps = [x[1] for x in batch]
    labels = [x[2] for x in batch]
    known_labels = [x[3] for x in batch]
    lengths = [x[4] for x in batch]
    inputs = [x[5] for x in batch]
    targets = [x[6] for x in batch]
    reversed_inputs = [x[7] for x in batch]

    inputs_padded = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    targets_padded = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True)
    reversed_inputs_padded = torch.nn.utils.rnn.pad_sequence(reversed_inputs, batch_first=True)

    return (
        torch.tensor(mmsis),
        timestamps,
        torch.tensor(labels),
        torch.tensor(known_labels),
        torch.tensor(lengths, dtype=torch.long),
        inputs_padded,
        targets_padded,
        reversed_inputs_padded,
    )


def get_dataset_paths(dataset):
    """
    Get dataset-specific file paths for different datasets.

    Args:
        dataset: Name of the dataset ('Bornholm' or 'Svalbard')

    Returns:
        Dictionary containing relevant file paths
    """
    print("Data path currently hardcoded...")
    if dataset == "Bornholm":
        return {
            "info_files": [
                "data/processed/Bornholm/Unlabelled Data/datasetInfo_AIS_Custom_01062021_30112021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl",
                "data/processed/Bornholm/Unlabelled Data/datasetInfo_AIS_Custom_01122021_31122021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl",
            ]
        }
    else:  # Svalbard
        return {
            "dict_path": "data/processed/Svalbard_Full/formatted_trajectories.pkl",
            "df_path": "data/processed/Svalbard_Full/df_ships.json",
        }


def get_cache_filenames(dataset, modelType, dataset_suffix=""):
    """
    Generate cache filenames based on dataset and model type.

    Args:
        dataset: Name of the dataset
        modelType: Type of model ('VRNN', 'RVAE', 'TrAISformer')

    Returns:
        Tuple of (trainset_cache_path, testset_cache_path)
    """
    if modelType == "VRNN":
        cache_suffix = "_discrete"
    elif modelType == "TrAISformer":
        cache_suffix = "_TrAISformer"
    else:  # RVAE
        cache_suffix = "_continuous"

    trainset_pkl = (
        f"model_comparisons/data/trainset_{dataset}{cache_suffix}_{dataset_suffix}_cached.pkl"
    )
    testset_pkl = (
        f"model_comparisons/data/testset_{dataset}{cache_suffix}_{dataset_suffix}_cached.pkl"
    )

    return trainset_pkl, testset_pkl


def load_datasets(
    modelType, dataset, testfile, segment_len, known_labels, quick_eval=False, dataset_suffix=""
):
    """
    Load or create training and test datasets with caching support.

    Args:
        modelType: Type of model ('VRNN', 'RVAE', 'TrAISformer')
        dataset: Name of dataset ('Bornholm', 'Svalbard')
        testfile: Path to test file (if None, uses legacy mode)
        segment_len: Maximum sequence length
        known_labels: Percentage of known labels
        quick_eval: If True, skip loading training set for evaluation

    Returns:
        Tuple of (trainset, testset) or (None, testset) for quick_eval
    """
    # Handle legacy mode (single file)
    if testfile is None:
        shipFileName = "default_ship_file"
        if modelType == "VRNN":
            trainset = dataset_utils.AISDataset_discrete(
                f"data/datasetInfo_{shipFileName}.pkl", known_labels=known_labels
            )
            testset = dataset_utils.AISDataset_discrete(
                f"data/datasetInfo_{shipFileName}.pkl",
                train_mean=trainset.mean,
                known_labels=1,
            )

        elif modelType == "TrAISformer":
            preproc_method = "maxmin"
            trainset = dataset_utils.AISDataset_TrAISformer(
                f"data/datasetInfo_{shipFileName}.pkl",
                seq_len=segment_len,
                known_labels=known_labels,
            )
            testset = dataset_utils.AISDataset_TrAISformer(
                f"data/datasetInfo_{shipFileName}.pkl",
                seq_len=segment_len,
                train_preproc=trainset.train_preproc,
                known_labels=1,
            )
        elif modelType == "RVAE":
            preproc_method = "standadize"
            trainset = dataset_utils.AISDataset(
                f"data/datasetInfo_{shipFileName}.pkl",
                seq_len=segment_len,
                preproc_method=preproc_method,
                known_labels=known_labels,
            )
            testset = dataset_utils.AISDataset(
                f"data/datasetInfo_{shipFileName}.pkl",
                seq_len=segment_len,
                train_preproc=trainset.train_preproc,
                preproc_method=preproc_method,
                known_labels=1,
            )
        else:
            assert False, f"Unsupported model type: {modelType}"
        return trainset, testset

    # Get dataset paths and cache filenames
    paths = get_dataset_paths(dataset)
    trainset_pkl, testset_pkl = get_cache_filenames(
        dataset, modelType, dataset_suffix=dataset_suffix
    )

    # Try to load from cache
    if os.path.exists(trainset_pkl) and os.path.exists(testset_pkl):
        print(f"Loading cached {dataset} datasets...")
        trainset = None
        if not quick_eval:
            with open(trainset_pkl, "rb") as f:
                trainset = pickle.load(f)
        with open(testset_pkl, "rb") as f:
            testset = pickle.load(f)
        return trainset, testset

    # Create datasets from scratch
    print(f"Creating {dataset} datasets...")

    if dataset == "Bornholm":
        trainset, testset = _create_bornholm_datasets(
            modelType, paths["info_files"], testfile, segment_len, known_labels
        )
    else:  # Svalbard
        trainset, testset = _create_svalbard_datasets(
            modelType, paths, testfile, segment_len, known_labels
        )

    # Save to cache
    print(f"Saving {dataset} datasets to cache...")
    with open(trainset_pkl, "wb") as f:
        pickle.dump(trainset, f, protocol=4)
    with open(testset_pkl, "wb") as f:
        pickle.dump(testset, f, protocol=4)

    return trainset, testset


def _create_bornholm_datasets(modelType, info_files, testfile, segment_len, known_labels):
    """Create Bornholm datasets for different model types."""
    if modelType == "VRNN":
        trainset = dataset_utils.CombinedAISDataset_discrete(infoPaths=info_files)
        testset = dataset_utils.AISDataset_discrete(
            testfile, train_mean=trainset.mean, known_labels=1, combined=True
        )
    elif modelType == "TrAISformer":
        trainset = dataset_utils.CombinedAISDataset_TrAISformer(
            infoPaths=info_files, seq_len=segment_len
        )
        testset = dataset_utils.AISDataset_TrAISformer(
            testfile,
            seq_len=segment_len,
            train_preproc=trainset.train_preproc,
            known_labels=1,
            combined=True,
        )
    elif modelType == "RVAE":
        preproc_method = "standadize"
        trainset = dataset_utils.CombinedAISDataset(
            infoPaths=info_files, seq_len=segment_len, preproc_method=preproc_method
        )
        testset = dataset_utils.AISDataset(
            testfile,
            seq_len=segment_len,
            train_preproc=(trainset.mean, trainset.std),
            preproc_method=preproc_method,
            known_labels=1,
            combined=True,
        )
    else:
        assert False, f"Unsupported model type: {modelType}"

    return trainset, testset


def _create_svalbard_datasets(modelType, paths, testfile, segment_len, known_labels):
    """Create Svalbard datasets for different model types."""
    # Load raw data
    track_dict = pd.read_pickle(paths["dict_path"])
    ship_type_df = pd.read_json(paths["df_path"])

    if modelType == "VRNN":
        trainset = dataset_utils.DictAISDataset_discrete(
            track_dict=track_dict,
            ship_type_df=ship_type_df,
        )
        testset = dataset_utils.DictAISDataset_discrete(
            track_dict=track_dict,
            ship_type_df=ship_type_df,
            train_mean=trainset.mean,
            known_labels=1,
        )
    elif modelType == "TrAISformer":
        trainset = dataset_utils.DictAISDataset_TrAISformer(
            track_dict=track_dict, ship_type_df=ship_type_df, seq_len=segment_len
        )
        testset = dataset_utils.DictAISDataset_TrAISformer(
            track_dict=track_dict,
            ship_type_df=ship_type_df,
            seq_len=segment_len,
            train_preproc=trainset.train_preproc,
            known_labels=1,
        )
    else:  # RVAE
        preproc_method = "standadize"
        trainset = dataset_utils.DictAISDataset(
            track_dict=track_dict,
            ship_type_df=ship_type_df,
            seq_len=segment_len,
            preproc_method=preproc_method,
        )
        testset = dataset_utils.DictAISDataset(
            track_dict=track_dict,
            ship_type_df=ship_type_df,
            seq_len=segment_len,
            train_preproc=trainset.train_preproc,
            preproc_method=preproc_method,
            known_labels=1,
        )

    # Clean up memory
    del track_dict

    return trainset, testset


def create_data_loaders(trainset, testset, batch_size, is_training=True, quick_eval=False):
    """
    Create PyTorch DataLoaders for training and testing.

    Args:
        trainset: Training dataset (can be None for quick_eval)
        testset: Test dataset
        batch_size: Batch size for data loaders
        is_training: Whether this is for training (affects shuffle and drop_last)
        quick_eval: If True, skip creating train_loader

    Returns:
        Tuple of (train_loader, test_loader) or (None, test_loader) for quick_eval
    """
    # Determine if we need padding based on sequence length variability
    needs_padding = testset.params["minTrackLength"] != testset.params["maxTrackLength"]
    collate_fn = PadSequence if needs_padding else None

    # Create test loader
    test_loader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=1,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # Create train loader (if needed)
    train_loader = None
    if not quick_eval and trainset is not None:
        train_loader = torch.utils.data.DataLoader(
            trainset,
            batch_size=batch_size,
            shuffle=is_training,
            num_workers=0,
            collate_fn=collate_fn,
            drop_last=is_training,
        )

    return train_loader, test_loader


def create_model(
    modelType,
    dataset,
    segment_len,
    latent_dim,
    recurrent_dim,
    numEncoders,
    numDecoders,
    device,
    dataset_ref=None,
):
    """
    Create and configure the specified model.

    Args:
        modelType: Type of model to create ('RVAE', 'VRNN', 'TrAISformer')
        dataset: Dataset name for TrAISformer config selection
        segment_len: Maximum sequence length
        latent_dim: Latent dimension size
        recurrent_dim: Recurrent dimension size
        numEncoders: Number of encoder layers
        numDecoders: Number of decoder layers
        device: PyTorch device
        dataset_ref: Reference dataset for getting data dimensions and stats

    Returns:
        Tuple of (model, base_model_name)
    """
    if modelType == "RVAE":
        preproc_method = "standadize"
        model = RVAE.RVAE(
            input_shape=dataset_ref.datadim,
            latent_shape=latent_dim,
            recurrent_shape=recurrent_dim,
            numEncoderLayers=numEncoders,
            numDecoderLayers=numDecoders,
            device=device,
        )
        base_name = f"modelRVAE_{preproc_method}"

    elif modelType == "VRNN":
        model = VRNN.VRNN(
            input_shape=dataset_ref.datadim,
            latent_shape=latent_dim,
            recurrent_shape=recurrent_dim,
            generative_bias=dataset_ref.mean,
            device=device,
        )
        base_name = "modelVRNN"

    elif modelType == "TrAISformer":
        # Import TrAISformer configuration
        sys.path.append("models")
        from Config import config, config_Svalbard
        from config_trAISformer import Config as TrAISformerConfig

        # Select appropriate data config based on dataset
        data_config = config() if dataset == "Bornholm" else config_Svalbard()

        # Calculate vocabulary sizes from data config
        lat_size = len(data_config.LAT_EDGES) - 1
        lon_size = len(data_config.LON_EDGES) - 1
        sog_size = len(data_config.SOG_EDGES) - 1
        cog_size = len(data_config.COG_EDGES) - 1

        # Create and configure TrAISformer
        cf = TrAISformerConfig()
        cf.lat_size = lat_size
        cf.lon_size = lon_size
        cf.sog_size = sog_size
        cf.cog_size = cog_size
        cf.full_size = lat_size + lon_size + sog_size + cog_size
        cf.n_embd = cf.n_lat_embd + cf.n_lon_embd + cf.n_sog_embd + cf.n_cog_embd
        cf.max_seqlen = segment_len
        cf.device = device

        model = TrAISformer.TrAISformer(cf)
        base_name = "modelTrAISformer"

    else:
        raise ValueError(f"Unsupported model type: {modelType}")

    return model, base_name


def construct_model_name(
    base_name,
    dataset,
    segment_len,
    prediction_len,
    latent_dim,
    recurrent_dim,
    modelType,
    attention,
    mutualInfo,
    predictor,
    model_suffix,
    custom_name=None,
):
    """
    Construct the full model name based on parameters.

    Args:
        base_name: Base model name from create_model
        dataset: Dataset name
        segment_len: Segment length
        prediction_len: Prediction length
        latent_dim: Latent dimension
        recurrent_dim: Recurrent dimension
        modelType: Model type
        attention: Whether attention is used
        mutualInfo: Whether mutual info is used
        predictor: Whether predictor is used
        model_suffix: Custom suffix
        custom_name: If provided, use this instead of constructing

    Returns:
        Complete model name string
    """
    if custom_name:
        return custom_name

    # Construct name components
    mutualInfoName = "_mutualInfo" if mutualInfo else ""
    predictorName = "_predictor" if predictor else ""

    # Handle segment naming
    segmentName = f"_maxSegment{segment_len}"

    # Combine all components
    full_name = (
        f"{base_name}{dataset}{predictorName}{mutualInfoName}_{segmentName}"
        f"_lat{latent_dim}_rec{recurrent_dim}{model_suffix}"
    )

    return full_name


def handle_reconstruction_errors(worker, test_loader, train_loader, modelName, quick_eval=False):
    """
    Handle computation and caching of reconstruction errors.

    Args:
        worker: Training worker object
        test_loader: Test data loader
        train_loader: Training data loader (can be None for quick_eval)
        modelName: Name of the model for file naming
        quick_eval: If True, only compute test errors

    Returns:
        None (modifies worker object in place)
    """
    if quick_eval:
        # Quick evaluation: only compute test reconstruction errors
        print("Computing test reconstruction errors...")
        worker.evaluate_testset_reconErrors(test_loader)

        # Save quick eval results
        recon_file = f"model_comparisons/outliers/testReconError_{modelName}.pkl"
        with open(recon_file, "wb") as f:
            pickle.dump(
                {"test_recon_loss": worker.recon_loss, "test_activatedBins": worker.activatedBins},
                f,
                protocol=4,
            )
        print(f"Quick evaluation saved to {recon_file}")
        return

    # Full evaluation: check for cached results
    map_recon_file = f"model_comparisons/outliers/mapReconError_{modelName}.pkl"
    test_recon_file = f"model_comparisons/outliers/testReconError_{modelName}.pkl"

    map_recon_exists = os.path.exists(map_recon_file)
    test_recon_exists = os.path.exists(test_recon_file)

    if map_recon_exists and test_recon_exists:
        print("Loading cached reconstruction errors...")
        worker.loadMapReconErrors()
        return

    print("Computing reconstruction errors...")

    # Compute training map if not cached
    if not map_recon_exists:
        print("Building training reconstruction error map...")
        if os.environ.get("SKIP_TRAINING_MAP") == "1":
            print("Using dummy training map for testing...")
            worker.create_dummy_map_reconErrors(train_loader)
        else:
            worker.constuct_logprob_map(train_loader)

        # Save intermediate training map
        temp_map_data = {"train_map_reconError": worker.map_reconError}
        with open(f"model_comparisons/outliers/mapReconError_temp_{modelName}.pkl", "wb") as f:
            pickle.dump(temp_map_data, f, protocol=4)
    else:
        print("Loading existing training map...")
        with open(map_recon_file, "rb") as f:
            data = pickle.load(f)
        worker.map_reconError = data["train_map_reconError"]

    # Compute test errors if not cached
    if not test_recon_exists:
        print("Evaluating test set reconstruction errors...")
        worker.evaluate_testset_reconErrors(test_loader)

        # Save test results
        test_data = {
            "test_recon_loss": worker.recon_loss,
            "test_activiatedBins": worker.activatedBins,
        }
        with open(test_recon_file, "wb") as f:
            pickle.dump(test_data, f, protocol=4)
    else:
        print("Loading existing test reconstruction errors...")
        with open(test_recon_file, "rb") as f:
            data = pickle.load(f)
        worker.recon_loss = data["test_recon_loss"]
        worker.activatedBins = data["test_activiatedBins"]

    # Save combined cache
    print("Creating combined cache file...")
    worker.saveMapReconErrors()


def perform_outlier_detection(worker, testset, modelName, prediction_len, predictor, modelType):
    """
    Perform outlier detection and save results.

    Args:
        worker: Training worker with computed reconstruction errors
        testset: Test dataset
        modelName: Model name for file saving
        prediction_len: Prediction length
        predictor: Whether predictor mode is enabled
        modelType: Type of model for determining detection method

    Returns:
        None (saves results to file)
    """
    print("Performing outlier detection...")

    # Create outlier detector
    detector = outlier_detection.anomalydetection(
        method="AContrario", lowerTail=(modelType in ["VRNN", "TrAISformer"])
    )

    # Prepare data for outlier detection
    lengths_to_use = [prediction_len] * len(testset) if predictor else testset.lengths
    recon_loss_samples = worker.recon_loss.shape[0]
    lengths_samples = len(lengths_to_use)

    # Handle dimension mismatches
    if recon_loss_samples != lengths_samples:
        print(
            f"Warning: Dimension mismatch - adjusting to {min(recon_loss_samples, lengths_samples)} samples"
        )
        min_samples = min(recon_loss_samples, lengths_samples)
        worker.recon_loss = worker.recon_loss[:min_samples]
        worker.activatedBins = worker.activatedBins[:min_samples]
        lengths_to_use = lengths_to_use[:min_samples]

    # Perform outlier detection
    outliers, Bk, abnormal_points, contrario_probs = detector.determineOutliers(
        worker.recon_loss, worker.activatedBins, worker.map_reconError, lengths_to_use
    )

    # Save results
    output = {
        "outliers": outliers,
        "bernoulliTestStatistic": Bk,
        "abnormal_points": abnormal_points,
        "contrario_probs": contrario_probs,
        "recon_loss": worker.recon_loss,
    }

    filename = f"model_comparisons/outliers/outliers_{modelName}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(output, f, protocol=4)

    print(f"Outlier detection results saved to {filename}")


def main(args):
    """
    Main function that orchestrates training or evaluation based on arguments.

    This function handles both training and evaluation modes by:
    1. Loading/creating datasets with caching
    2. Creating the appropriate model
    3. Setting up data loaders and optimizers
    4. Running training OR evaluation with outlier detection
    """
    # Extract arguments for cleaner code
    train_mode = args.train
    eval_mode = args.evaluate
    modelType = args.modelType
    dataset = args.dataset
    quick_eval = args.quick_eval

    # Setup device and get class information
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    classnames, nClasses = dataset_utils.classNames()

    # Validate mode selection
    if not train_mode and not eval_mode:
        raise ValueError("Must specify either --train or --evaluate")

    # Load datasets (shared between training and evaluation)
    print(f"Loading {dataset} dataset for {modelType} model...")
    trainset, testset = load_datasets(
        modelType=modelType,
        dataset=dataset,
        testfile=args.testfile,
        segment_len=args.segment_len,
        known_labels=args.known_labels,
        quick_eval=(eval_mode and quick_eval),
    )

    # Create data loaders
    train_loader, test_loader = create_data_loaders(
        trainset=trainset,
        testset=testset,
        batch_size=args.batch_size,
        is_training=train_mode,
        quick_eval=(eval_mode and quick_eval),
    )

    # Create model (use testset as reference since it's always available)
    model, base_model_name = create_model(
        modelType=modelType,
        dataset=dataset,
        segment_len=args.segment_len,
        latent_dim=args.latent_dim,
        recurrent_dim=args.recurrent_dim,
        numEncoders=args.numEncoders,
        numDecoders=args.numDecoders,
        device=device,
        dataset_ref=trainset if trainset else testset,
    )

    # Construct full model name
    modelName = construct_model_name(
        base_name=base_model_name,
        dataset=dataset,
        segment_len=args.segment_len,
        prediction_len=args.prediction_len,
        latent_dim=args.latent_dim,
        recurrent_dim=args.recurrent_dim,
        modelType=modelType,
        attention=args.attention,
        mutualInfo=args.mutualInfo,
        predictor=args.predictor,
        model_suffix=args.run_suffix,
        custom_name=args.model_name,
    )

    print(f"Model name: {modelName}")

    # Setup optimizer and scheduler (used by both training and evaluation)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.milestones, gamma=0.3
    )

    # Move model to device
    model.to(device)

    if train_mode:
        """TRAINING MODE"""
        print("Starting training...")

        # Setup for training
        epoch = 0
        if args.load_model:
            print("Loading existing model...")
            model.load_state_dict(
                torch.load(f"model_comparisons/models/{modelName}.pth", map_location=device)
            )
            with open(f"model_comparisons/models/{modelName}_curves.pkl", "rb") as f:
                epoch = len(pickle.load(f)["loss_tot"])

        # Setup annealing and training worker
        annealing = training.annealing(
            10 if epoch == 0 else 0,
            len(train_loader),
            args.kl_weight,
            args.kl_anneling_start,
            args.augment_weight,
            args.augment_anneling_start,
        )

        worker = training.training(
            args.num_epochs,
            epoch,
            model,
            optimizer,
            scheduler,
            annealing,
            modelName,
            augment=args.augment_weight > 0,
            predictor=args.predictor,
        )

        # Run training
        worker.train(train_loader, test_loader)
        print("Training completed!")

    if eval_mode:
        """EVALUATION MODE"""
        print("Starting evaluation...")

        # Load trained model
        print("Loading trained model...")
        model.load_state_dict(
            torch.load(f"model_comparisons/models/{modelName}.pth", map_location=device)
        )
        with open(f"model_comparisons/models/{modelName}_curves.pkl", "rb") as f:
            epoch = len(pickle.load(f)["loss_tot"])

        # Setup evaluation worker
        if quick_eval:
            annealing = training.annealing(
                0,
                len(test_loader),
                args.kl_weight,
                args.kl_anneling_start,
                args.augment_weight,
                args.augment_anneling_start,
            )
        else:
            annealing = training.annealing(
                0,
                len(train_loader),
                args.kl_weight,
                args.kl_anneling_start,
                args.augment_weight,
                args.augment_anneling_start,
            )

        worker = training.training(
            args.num_epochs,
            epoch,
            model,
            optimizer,
            scheduler,
            annealing,
            modelName,
            augment=args.augment_weight > 0,
            predictor=args.predictor,
        )

        # Handle reconstruction error computation
        handle_reconstruction_errors(worker, test_loader, train_loader, modelName, quick_eval)

        # Skip outlier detection for quick evaluation
        if quick_eval:
            print("Quick evaluation completed!")
            return

        # Clean up memory before outlier detection
        del train_loader, test_loader
        if trainset:
            del trainset

        # Perform outlier detection
        perform_outlier_detection(
            worker, testset, modelName, args.prediction_len, args.predictor, modelType
        )

        # Final save attempt
        try:
            worker.saveMapReconErrors()
        except Exception as e:
            print(f"Could not save MapReconErrors: {e}")

        print("Evaluation completed!")


def parse_arguments(argv):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train or evaluate AIS trajectory models")

    # Mode selection
    parser.add_argument("--train", action="store_true", help="Train model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate model")
    parser.add_argument(
        "--load_model", action="store_true", help="Continue training from saved model"
    )
    parser.add_argument(
        "--quick_eval",
        action="store_true",
        help="Only compute test reconstruction errors, skip full evaluation",
    )

    # Model configuration
    parser.add_argument(
        "--modelType",
        type=str,
        choices=["RVAE", "VRNN", "TrAISformer"],
        required=True,
        help="Model type to train/evaluate",
    )
    parser.add_argument(
        "--model_name", type=str, help="Custom model name (overrides automatic name construction)"
    )
    parser.add_argument(
        "--run_suffix", type=str, default="", help="Suffix to add to model name for versioning"
    )

    # Model architecture
    parser.add_argument("--latent_dim", type=int, default=100, help="Latent space dimension")
    parser.add_argument("--recurrent_dim", type=int, default=100, help="Recurrent layer dimension")
    parser.add_argument(
        "--decoder_recurrent_dim", type=int, default=100, help="Decoder recurrent dimension"
    )
    parser.add_argument("--numEncoders", type=int, default=1, help="Number of encoder layers")
    parser.add_argument("--numDecoders", type=int, default=1, help="Number of decoder layers")
    parser.add_argument("--bidirectional", action="store_true", help="Use bidirectional encoder")
    parser.add_argument("--attention", action="store_true", help="Use attention mechanism")

    # Data configuration
    parser.add_argument(
        "--dataset",
        type=str,
        default="Bornholm",
        choices=["Bornholm", "Svalbard"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--testfile",
        type=str,
        default="model_comparisons/data/Labelled_Data/datasetInfo_AIS_Custom_13122021_13122021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl",
        help="Path to test data file",
    )
    parser.add_argument(
        "--known_labels", type=float, default=1.0, help="Percentage of labels known to model"
    )
    parser.add_argument("--segment_len", type=int, default=361, help="Maximum sequence length")
    parser.add_argument("--prediction_len", type=int, default=0, help="Prediction sequence length")

    # Training configuration
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument(
        "--milestones", nargs="+", type=int, default=[], help="Epochs for learning rate decay"
    )

    # Loss configuration
    parser.add_argument("--kl_weight", type=int, default=1, help="KL divergence loss weight")
    parser.add_argument(
        "--augment_weight", type=float, default=0.0, help="Augmentation loss weight"
    )
    parser.add_argument(
        "--kl_anneling_start", type=int, default=0, help="KL annealing start value"
    )
    parser.add_argument(
        "--augment_anneling_start",
        type=float,
        default=0.0,
        help="Augmentation annealing start value",
    )

    # Additional options
    parser.add_argument("--mutualInfo", action="store_true", help="Use mutual information (DSAE)")
    parser.add_argument("--predictor", action="store_true", help="Enable prediction mode")
    parser.add_argument("--f_dim", type=int, default=20, help="Static latent dimension (DSAE)")
    parser.add_argument("--z_dim", type=int, default=100, help="Dynamic latent dimension (DSAE)")

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_arguments(sys.argv[1:]))
