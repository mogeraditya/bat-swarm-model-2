import bisect
import sys

import numpy as np

sys.path.append("./src/")


def find_sum_of_db(list_of_spls):
    """Compute the sum of SPL values in dB."""
    temporary_sum = sum(10 ** (spl / 20) for spl in list_of_spls if spl != 0)

    return 0 if temporary_sum == 0 else np.round(20 * np.log10(temporary_sum), 2)


def generate_empty_matrix(parameters_df):
    """Generate an empty sensory matrix and its corresponding angles."""
    angular_resolution = np.radians(parameters_df["BAT_ANGULAR_RESOLUTION"])

    spatial_grid_theta = np.arange(
        -np.pi,
        np.pi,
        angular_resolution,
    )

    return (
        np.zeros((1, len(spatial_grid_theta))),
        spatial_grid_theta,
    )


def convert_angles_to_negpi_to_pi(list_of_angles):
    return np.array(
        [
            (angle % (-np.sign(angle) * np.pi) if abs(angle) > np.pi else angle)
            for angle in list_of_angles
        ]
    )


def find_indices_corresponding_to_hearing_range(
    parameters_df,
    spatial_grid_theta,
    angle_between_reference_axis_and_bat,
    hearing_range,
):
    bat_angular_resolution = np.radians(parameters_df["BAT_ANGULAR_RESOLUTION"])

    angles_to_hearing_range = np.arange(
        -hearing_range + angle_between_reference_axis_and_bat,
        # + np.radians(90),  # TODO :FLAG
        hearing_range + angle_between_reference_axis_and_bat,
        # + np.radians(90)  # TODO : FLAG
        +bat_angular_resolution / 2,
        bat_angular_resolution,
    )

    angles_to_hearing_range = convert_angles_to_negpi_to_pi(angles_to_hearing_range)

    indices= [
        bisect.bisect_left(spatial_grid_theta, angle) % len(spatial_grid_theta)
        for angle in angles_to_hearing_range
    ] 
    # TODO : test
    #remove duplicates
    indices = list(set(indices))

    return indices

def remove_consistent_cells(hearing_range_indices, column_labels_of_cells):
    modified_hearing_range_indices = [i for i in hearing_range_indices if i not in column_labels_of_cells]
    return modified_hearing_range_indices


def modify_matrix_based_on_hearing_range(
    matrix,
    angle_between_reference_axis_and_bat,
    parameters_df,
    angle_threshold,
    column_labels_of_cells = np.array([])
):
    angular_resolution = np.radians(parameters_df["BAT_ANGULAR_RESOLUTION"])

    spatial_grid_theta = np.arange(
        -np.pi,
        np.pi,
        angular_resolution,
    )

    hearing_range = np.radians(angle_threshold)

    hearing_range_indices = find_indices_corresponding_to_hearing_range(
        parameters_df,
        spatial_grid_theta,
        angle_between_reference_axis_and_bat,
        hearing_range,
    )
    if len(column_labels_of_cells)!=0:
        # print(f"pre {hearing_range_indices}")
        hearing_range_indices = remove_consistent_cells(hearing_range_indices, column_labels_of_cells)
        # print(f"consistent cells {column_labels_of_cells}")
        # print(f"post {hearing_range_indices}")
    # hearing_range_indices = remove_consistent_cells(hearing_range_indices, column_labels_of_cells)

    matrix_array = np.asarray(matrix)
    matrix_based_on_hearing_range = np.zeros_like(matrix_array)

    matrix_based_on_hearing_range[0, hearing_range_indices] = matrix_array[
        0, hearing_range_indices
    ]

    return (
        matrix_based_on_hearing_range,
        np.asarray(hearing_range_indices, dtype=int),
    )


def convert_detected_sounds_into_grids_loudest_sound(
    heard_sounds,
    parameters_df,
    bat_direction,
    allocentric_axis_y,
):
    spatial_reference_frame = parameters_df["SPATIAL_REFERENCE_FRAME"]

    matrix_spatial_grid, spatial_grid_theta = generate_empty_matrix(parameters_df)

    store_grid = matrix_spatial_grid.copy()
    store_grid_sum = matrix_spatial_grid.copy()

    if len(heard_sounds) == 0:
        return store_grid_sum, spatial_grid_theta

    for sound_object in heard_sounds:
        if spatial_reference_frame == "allocentric":
            theta = allocentric_axis_y.angle_between(sound_object["incident_direction"])

        elif spatial_reference_frame == "egocentric":
            theta = bat_direction.angle_between(sound_object["incident_direction"])

        else:
            raise ValueError(
                "SPATIAL_REFERENCE_FRAME must be either "
                "'allocentric' or 'egocentric'."
            )

        grid_column_index = bisect.bisect_left(spatial_grid_theta, theta) % len(
            spatial_grid_theta
        )

        sound_max_intensity = np.max(sound_object["all_spl_values"])

        store_grid[0, grid_column_index] = max(
            store_grid[0, grid_column_index],
            sound_max_intensity,
        )

        store_grid_sum[0, grid_column_index] = find_sum_of_db(
            [
                store_grid_sum[0, grid_column_index],
                sound_max_intensity,
            ]
        )

    # Preserve the existing behaviour: return the loudest value per cell.
    return store_grid, spatial_grid_theta


def select_cell_to_respond_to(
    matrix,
    intensity_threshold,
    neighbour_selection,
):
    """Select a response direction from cells above a threshold.

    Returns:
        tuple:
            selected_index:
                The selected direction index.

            selected_intensity:
                A representative intensity from the active cells.

                For "loudest" and "random", this is the intensity of the
                selected cell. For "average", it is the arithmetic mean
                intensity of all active cells.

    Notes:
        For "average", selected_index is the circular mean of the active
        indices. It does not have to be one of the active indices.
    """
    flat_matrix = np.asarray(matrix).ravel()

    candidates = np.flatnonzero(flat_matrix > intensity_threshold)

    if candidates.size == 0:
        matrix_max = float(np.max(flat_matrix)) if flat_matrix.size else "empty"

        raise ValueError(
            "No cells exceed the intensity threshold. "
            f"threshold={intensity_threshold}, "
            f"matrix_max={matrix_max}"
        )

    active_intensities = flat_matrix[candidates]

    if neighbour_selection == "loudest":
        selected_index = int(candidates[np.argmax(active_intensities)])

        selected_intensity = float(flat_matrix[selected_index])

        return selected_index, selected_intensity

    if neighbour_selection == "random":
        selected_index = int(np.random.choice(candidates))

        selected_intensity = float(flat_matrix[selected_index])

        return selected_index, selected_intensity

    if neighbour_selection == "average":
        number_of_cells = flat_matrix.size

        # Treat the grid indices as positions around a circle.
        candidate_angles = 2.0 * np.pi * candidates / number_of_cells

        mean_sin = np.mean(np.sin(candidate_angles))
        mean_cos = np.mean(np.cos(candidate_angles))
        mean_vector_length = np.hypot(mean_sin, mean_cos)

        if mean_vector_length < 1e-12:
            # There is no unique circular mean, for example when two
            # equally weighted active cells are exactly opposite.
            #
            # Use the loudest active cell as a deterministic fallback.
            # np.argmax chooses the first one when intensities are tied.
            selected_index = int(candidates[np.argmax(active_intensities)])
        else:
            mean_angle = np.arctan2(mean_sin, mean_cos) % (2.0 * np.pi)

            # Convert the circular mean angle to the nearest grid index.
            selected_index = (
                int(np.floor(mean_angle * number_of_cells / (2.0 * np.pi) + 0.5))
                % number_of_cells
            )

        # The averaged index can point to an inactive cell. Therefore,
        # do not obtain the representative intensity from selected_index.
        selected_intensity = float(np.mean(active_intensities))

        return selected_index, selected_intensity

    if neighbour_selection == "weighted_average":
        weights = np.asarray(active_intensities, dtype=float)
        weight_sum = weights.sum()

        number_of_cells = flat_matrix.size
        candidate_angles = 2.0 * np.pi * candidates / number_of_cells

        if weight_sum <= 1e-12:
            # No usable intensity weights; use the unweighted logic or another fallback.
            selected_index = int(candidates[np.argmax(active_intensities)])
        else:
            mean_sin = np.sum(weights * np.sin(candidate_angles)) / weight_sum
            mean_cos = np.sum(weights * np.cos(candidate_angles)) / weight_sum

            mean_vector_length = np.hypot(mean_sin, mean_cos)

            if mean_vector_length < 1e-12:
                selected_index = int(candidates[np.argmax(weights)])
            else:
                mean_angle = np.arctan2(mean_sin, mean_cos) % (2.0 * np.pi)
                selected_index = (
                    int(np.floor(mean_angle * number_of_cells / (2.0 * np.pi) + 0.5))
                    % number_of_cells
                )

        selected_intensity = float(np.mean(active_intensities))
        return selected_index, selected_intensity

    raise ValueError(
        "NEIGHBOUR_SELECTION should be 'loudest', 'random', "
        "or 'average' in the parameters file."
    )


def given_matrix_find_cell_to_respond_to_loudest_sound(
    matrix,
    parameters_df,
    bat_direction,
    allocentric_axis_y,
    id,
    previous_output_cell,
    columns_w_consistent_cells,
):
    """Select a cell, its representative intensity, and response type.

    Returns:
        tuple:
            output_cell_number:
                A tuple in the form ``(row, column)``.

            selected_intensity:
                Intensity used for response metadata/debugging.

            response_type:
                ``"repulsion_passive"``, ``"attraction_passive"``,
                or ``None`` when there is no response.
    """
    del id  # Currently unused, retained for API compatibility.

    matrix = np.asarray(matrix)

    angle_between_reference_axis_and_bat = allocentric_axis_y.angle_between(
        bat_direction
    )

    (
        matrix_based_on_attraction_range,
        attraction_range_indices,
    ) = modify_matrix_based_on_hearing_range(
        matrix,
        angle_between_reference_axis_and_bat,
        parameters_df,
        parameters_df["ANGLE_RANGE_FOR_ATTRACTION"],
        column_labels_of_cells = columns_w_consistent_cells
    )

    (
        matrix_based_on_repulsion_range,
        repulsion_range_indices,
    ) = modify_matrix_based_on_hearing_range(
        matrix,
        angle_between_reference_axis_and_bat,
        parameters_df,
        parameters_df["ANGLE_RANGE_FOR_REPULSION"],
    )

    intensity_threshold_for_attraction = parameters_df["SPL_THRESHOLD_FOR_ATTRACTION"]

    intensity_threshold_for_repulsion = parameters_df["SPL_THRESHOLD_FOR_REPULSION"]

    neighbour_selection = parameters_df.get(
        "NEIGHBOUR_SELECTION",
        "random",
    )

    is_bat_doing_repulsion = bool(
        np.any(matrix_based_on_repulsion_range > intensity_threshold_for_repulsion)
    )

    is_bat_doing_attraction = bool(
        np.any(matrix_based_on_attraction_range > intensity_threshold_for_attraction)
    )
    # if is_bat_doing_attraction:
    #     print(f"{parameters_df["ANGLE_RANGE_FOR_ATTRACTION"]}")
    if not is_bat_doing_attraction:
        # print(f"{parameters_df["ANGLE_RANGE_FOR_ATTRACTION_MAX"]}")
        (
        matrix_based_on_attraction_range,
        attraction_range_indices,
        ) = modify_matrix_based_on_hearing_range(
            matrix,
            angle_between_reference_axis_and_bat,
            parameters_df,
            parameters_df["ANGLE_RANGE_FOR_ATTRACTION_MAX"],
            column_labels_of_cells = columns_w_consistent_cells
        )
        is_bat_doing_attraction = bool(
        np.any(matrix_based_on_attraction_range > intensity_threshold_for_attraction)
        )
    # Repulsion has priority when both thresholds are satisfied.
    if is_bat_doing_repulsion:
        response_type = "repulsion_passive"

        previous_column = previous_output_cell[1]

        if (
            np.isfinite(previous_column)
            and int(previous_column) in repulsion_range_indices
            and matrix_based_on_repulsion_range[0, int(previous_column)]
            > intensity_threshold_for_repulsion
        ):
            selected_column = int(previous_column)
            selected_intensity = float(
                matrix_based_on_repulsion_range[0, selected_column]
            )

            return (
                (0, selected_column),
                selected_intensity,
                response_type,
            )

        (
            selected_column,
            selected_intensity,
        ) = select_cell_to_respond_to(
            matrix_based_on_repulsion_range,
            intensity_threshold_for_repulsion,
            neighbour_selection,
        )

        return (
            (0, selected_column),
            selected_intensity,
            response_type,
        )

    if is_bat_doing_attraction:
        response_type = "attraction_passive"

        previous_column = previous_output_cell[1]

        if (
            np.isfinite(previous_column)
            and int(previous_column) in attraction_range_indices
            and matrix_based_on_attraction_range[0, int(previous_column)]
            > intensity_threshold_for_attraction
        ):
            selected_column = int(previous_column)
            selected_intensity = float(
                matrix_based_on_attraction_range[0, selected_column]
            )

            return (
                (0, selected_column),
                selected_intensity,
                response_type,
            )

        (
            selected_column,
            selected_intensity,
        ) = select_cell_to_respond_to(
            matrix_based_on_attraction_range,
            intensity_threshold_for_attraction,
            neighbour_selection,
        )

        return (
            (0, selected_column),
            selected_intensity,
            response_type,
        )

    # No cells exceeded either threshold.
    return (
        (np.nan, np.nan),
        np.nan,
        None,
    )


def given_time_and_angle_return_direction_loudest_sound(
    intensity,
    angle_of_activated_cell,
    parameters_df,
    bat_direction,
    allocentric_axis_y,
    response_type=None,
):
    """Return the new direction and response type.

    ``response_type`` should be supplied explicitly because a circularly
    averaged direction may point to an inactive cell.

    ``intensity`` is retained for compatibility and validation.
    """
    spatial_reference_frame = parameters_df["SPATIAL_REFERENCE_FRAME"]

    angular_resolution = np.radians(parameters_df["BAT_ANGULAR_RESOLUTION"])

    noise_in_angle = np.random.uniform(
        -angular_resolution / 2,
        angular_resolution / 2,
    )

    angle_of_next_direction = (
        angle_of_activated_cell - angular_resolution / 2 + noise_in_angle
    )

    if spatial_reference_frame == "allocentric":
        angle_of_next_direction += bat_direction.angle_between(allocentric_axis_y)
    elif spatial_reference_frame != "egocentric":
        raise ValueError(
            "SPATIAL_REFERENCE_FRAME must be either " "'allocentric' or 'egocentric'."
        )

    # Backward-compatible inference for callers that do not supply
    # response_type. The updated caller should always provide it.
    if response_type is None:
        if intensity > parameters_df["SPL_THRESHOLD_FOR_REPULSION"]:
            response_type = "repulsion_passive"
        elif intensity > parameters_df["SPL_THRESHOLD_FOR_ATTRACTION"]:
            response_type = "attraction_passive"
        else:
            raise ValueError(
                "The selected response intensity is below both " "response thresholds."
            )

    if response_type == "repulsion_passive":
        angle_of_next_direction += np.pi

    elif response_type != "attraction_passive":
        raise ValueError(
            "response_type must be 'repulsion_passive' or "
            f"'attraction_passive', got {response_type!r}."
        )

    direction_towards_collective = bat_direction.rotate(angle_of_next_direction).normalize()
    self_direction = bat_direction.normalize()

    combined_direction = (
        self_direction * parameters_df["PROPENSITY_TO_KEEP_HEADING"]
        + direction_towards_collective
        * parameters_df["PROPENSITY_TO_MOVE_TO_COLLECTIVE"]
    )

    # The two weighted unit vectors can cancel exactly (e.g. equal propensities
    # and a 180-degree repulsion turn), which would make normalize() divide by
    # zero. Fall back to the current heading in that case.
    if combined_direction.magnitude() < 1e-12:
        next_direction = self_direction
    else:
        next_direction = combined_direction.normalize()
    
    return next_direction, response_type
