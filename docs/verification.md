# Verification

Which tests hold which promise, so a change knows what it must keep passing. How the code keeps each promise is in [architecture.md](architecture.md) and the modules' doc comments; how a test builds its scene is in the test's doc comment.

## Running the tests

```bash
BATCHPLAN_REQUIRE_GPU=1 cargo test --release                       # fail instead of skipping GPU tests without a GPU
BATCHPLAN_REQUIRE_GPU=1 cargo test --release --features usd        # and the OpenUSD tests
BATCHPLAN_REQUIRE_GPU=1 cargo test --release -p batchplan-data --features lerobot   # training data and its guide’s code
cargo test --release -p batchplan-data --no-default-features --features lerobot     # training data, CPU-only
cargo test --release --no-default-features --features plan          # the CPU-only planner build
cargo test --release --no-default-features                         # the onboard control build
(cd python && BATCHPLAN_REQUIRE_GPU=1 uv run pytest)               # the bindings, the MuJoCo cross-check among them
```

Without `BATCHPLAN_REQUIRE_GPU`, tests that need a GPU skip silently when no adapter exists. CI runs them on Linux with the kernels on Mesa's llvmpipe. The library's run compiles the guides' code as doctests. `scripts/validate_lerobot.py` and `scripts/validate_usd.py` check exports and USD loading against `lerobot` and Pixar's `usd-core`.

A bound below is what its test asserts; tests print what they measured with `--nocapture`. "On every device" is the CPU device and, where an adapter exists, the GPU. The GPU is held to the CPU, and the SIMD lanes and the kernels to the scalar reference `cpu::collision`, as [CLAUDE.md](../CLAUDE.md) requires.

## Devices agree

- **Clearances, costs and gradients** within 1e-4 m, 1e-3 relative and 1e-3 of the gradient's norm, over 20,000 configurations and every obstacle kind: `evaluate_matches_cpu`, `evaluate_matches_cpu_for_every_obstacle_kind`.
- **IK:** the devices agree on whether each seed succeeds for at least 97% of 4,096 seeds, and every GPU solution is one by the CPU's model: `ik_matches_cpu`. A step moves a seed by more than 1e-6 rad or leaves it at rest: `ik_steps_move_a_seed_or_leave_it_at_rest`.
- **Plans** the GPU reports valid pass the CPU's check at 4× denser interpolation: `gpu_plans_are_collision_free_under_cpu_check`.
- **Input:** a malformed batch is an `Err` on both devices (`malformed_batches_are_errors_on_every_device`); each options type's `check()` returns its call's input error and passes the defaults; a batch past what 32 bits count is refused before it is allocated (`a_batch_past_what_32_bits_count_is_refused_before_it_is_allocated`).
- **Not the batch:** IK solves a problem bit for bit alike alone, in a batch, across a GPU's chunks and beside problems past the reach bound (on a GPU, on one side of its lane switch); plans, optimization seeds included, likewise; `evaluate` gives the same clearances to the bit, cost and gradient within 1e-4: `ik_does_not_depend_on_the_batch`, `plans_do_not_depend_on_the_batch`, `evaluation_does_not_depend_on_the_batch`, `each_answer_is_planned_in_its_problems_world`.
- **Warm-up** builds what first calls would and changes no result: `warming_up_builds_what_first_calls_would_and_changes_no_result`.

## Collision

- **Obstacle distances** of every kind have unit gradients matching finite differences, and match closed forms for cylinders and capsules: `obstacle_distances_are_exact_and_differentiable`, `round_obstacle_distances_match_closed_forms`.
- **SIMD lanes** give the scalar twin's clearances to 2e-5 m over 3,000 configurations against every obstacle kind, on the Panda (fingers locked, sliding, holding a box), the 2F-85 and the UR5e, at the best SIMD level and the baseline: `lanes_match_the_scalar_twin_on_every_robot`, `guarded_clearances_match_scalar_twin`, `clustered_self_collision_matches_all_pairs_reference`. The first two hold the lanes' collision cost to 2e-5 of the twin's and its gradient to 2e-4 of its largest entry, with joints held too, and each configuration's to the bit whatever is priced beside it. An IK step in lanes is the scalar step's within 5e-4 rad: `an_ik_step_in_lanes_is_the_scalar_twins`.
- **Allowed contacts:** a link collides with an obstacle until the world lets it touch, and only that link may; IK, plans and `MeshModel` skip the same pairs: `links_touch_only_the_obstacles_the_world_lets_them`, `ik_grasps_inside_an_object_only_where_the_hand_may_touch_it`, `mesh_checks_skip_what_the_world_lets_touch`. A guarded touch lets a hand slide and not plunge: `guarded_clearance_allows_sliding_and_blocks_plunging_on_both_devices`. Unknown links and obstacle indices are input errors; removing an obstacle takes its touches with it and renumbers the rest.
- **Rotations a thousandth off unit** place shapes, held shapes, grasps, parts and cameras as the unit rotation does, on every device: `an_obstacle_turned_by_a_rotation_not_quite_unit_is_not_stretched`, `a_camera_turned_by_a_rotation_not_quite_unit_sees_the_same`.
- **Mesh clearances** match closed forms to 0.1 mm, a concave link is measured on its surface, and fitted spheres never read farther than the meshes: `clearances_to_every_obstacle_kind_are_exact`, `concave_links_are_measured_on_their_surface_not_their_hull`, `spheres_never_read_farther_than_the_meshes`.

## Distance grids

- **Gradients** match finite differences inside a grid and past its box: `grid_gradients_match_finite_differences`, `grid_collision_gradients_match_finite_differences`.
- **Devices** agree within 1e-4 m and 1e-3 of the gradient's norm, several grids in a world and a grid shared between worlds included: `ik_matches_cpu_among_grids`, `trajopt_directions_match_cpu_element_wise_past_grids`.
- **Grids err toward collision:** a mesh grid reads at most the true distance and no more than a voxel diagonal less; a point grid never reads beyond its solid voxels; open and non-manifold meshes are refused: `mesh_grids_are_conservative_within_a_voxel_diagonal`, `point_grids_never_read_beyond_their_solid_voxels`, `open_and_non_manifold_meshes_are_refused`.
- **Several shells** are the solid they wind around, every point within half a voxel diagonal of its distance: `mesh_grids_of_several_shells_are_the_solid_they_wind_around`, `a_mesh_of_thousands_of_triangles_reads_as_its_solid`.
- **Ruled out by its box,** a grid gives the clearances of checking every sphere: `a_grid_reaches_past_its_box_as_far_as_its_faces_say`, `the_least_on_a_grids_faces_is_found_on_every_face`.

## Planning

Searches and shortcuts run on CPU threads on every device (`cpu::run_searches`), so their bounds are asserted on the CPU.

- **Trajectory optimization:** the first step's direction matches finite differences of the smoothness and the full cost; GPU and CPU directions agree within 1e-2 of their largest entry at the first step and the fourth; both lower the cost alike: `trajopt_smoothness_gradient_matches_its_cost`, `trajopt_directions_match_cpu_element_wise`, `trajopt_lowers_the_cost_as_far_as_the_cpu`, `lbfgs_direction_applies_the_bfgs_inverse_hessian`.
- **Edge checks** answer as checking every state, identically on CPU and GPU: `every_device_answers_edge_queries_alike`, `edges_keep_their_clearance_away_from_the_ends`.
- **RRT-Connect:** every edge is free under a 4× denser check; a line a small ball blocks is bent within 10% of its length; 48 Panda reaches past a 20 cm ball average under 5.5% longer than straight, at most five over 10%; a path no spline follows is searched again: `a_line_a_small_ball_grazes_is_bent_around_it`, `plans_around_a_ball_on_the_straight_line_stay_near_it`, `a_path_no_spline_follows_is_searched_again`.
- **Search internals:** the k-d tree finds what a scan finds, and a search helped by other threads grows the trees it grows alone, bit for bit: `the_kd_tree_finds_the_nearest_node`, `a_helped_search_grows_the_trees_it_would_alone`.
- **Splines** pass through their pinned waypoints, turn through blended pins without stopping, and are checked at samples no farther apart than edges: `splines_pass_through_their_pinned_waypoints`, `blended_pins_turn_without_stopping`, `checked_samples_are_spaced_as_edges_are`, `rechecks_start_where_the_spline_changed`.
- **Shortcutting** never lengthens a path or moves its ends, and straightens a joint that swings back: `searched_paths_keep_clear_shorten_and_are_planned`, `shortcutting_straightens_a_joint_that_swings_back`.
- **`plan`** solves at least 20 of 24 UR5e far reaches, identically on CPU and GPU: `far_reaches_plan_clear_and_alike_on_every_device`. Continuous joints turn the short way unless it is blocked: `continuous_joints_turn_the_short_way_unless_it_is_blocked`. A pose goal ends at the pose, at the solution nearest the start: `a_pose_goal_ends_with_the_hand_at_the_pose_on_every_device`, `a_pose_goal_ends_at_the_solution_nearest_the_start`.
- **Several hands:** IK toward two arms' targets solves at least 28 of 32 problems, an untargeted arm staying at its seed; hands sharing joints solve 32 of 32, a GPU step within 1e-4 rad of the CPU's for one seed, 4e-4 among three: `ik_reaches_both_hands_targets_at_once`, `the_collision_push_keeps_both_hands_at_their_targets`, `ik_steps_of_hands_sharing_joints_match_cpu`.
- **Held joints** stay bit for bit where the seed has them, through IK, searches and optimization: `ik_holds_the_joints_a_problem_names`, `plans_hold_an_arm_still`, `bends_leave_held_joints_alone`.

## Constraints

- **Kept along the path:** a gripper carried past a pillar stays within 5° of upright at 1 kHz on every valid path, searched or optimized; box, tilt and twist bounds hold together: `a_gripper_carried_past_a_pillar_stays_upright`, `hands_stay_in_their_box_and_twist`, `an_arm_carries_upright_while_the_other_waits`.
- **Relative to another hand:** a tray carried level keeps the right hand within 2 mm and 0.02 rad of its place in the left's frame at 1 kHz, carries averaging within 1.14 times the unconstrained length; a goal 1.5 mm off plans, 4 mm off is an input error: `two_hands_carry_a_tray_level_between_them`.
- **Seeds and splines:** an optimized seed that breaks its constraints is invalid; a spline too short for a 1° bound is repaired or grows: `optimized_seeds_that_break_their_constraints_are_invalid`, `short_splines_are_repaired_within_their_constraints`, `splines_too_short_for_their_paths_grow`.
- **Checks and compositions:** validation refuses a path that breaks its constraints between its ends; blends, places and replans keep theirs: `validation_refuses_paths_that_break_their_constraints`, `blends_keep_the_sequence_constraints`, `a_place_carries_the_box_upright`, `replans_keep_the_constraints_the_trajectory_was_planned_with`.
- **Same everywhere:** alone, among unconstrained problems and on either device: `constrained_plans_do_not_depend_on_the_batch_or_device`.
- **Inside:** the lanes judge constraints as the scalar test does; GPU steps match the CPU's within 1e-3 of their largest entry at the first step and 1e-2 at the second: `lanes_keep_constraints_as_the_scalar_test_does`, `rows_change_at_their_rates`, `constrained_trajopt_directions_match_cpu_element_wise`.

## Trajectories and timing

- **Limits:** velocity, acceleration and jerk within their limits along the whole length, the binding one reached, exactly at rest at both ends: `trajectories_stay_within_limits_everywhere`, `samples_of_a_path_along_a_limit_stay_within_it`, `many_paths_are_timed_in_one_call_as_each_alone`.
- **`at` and `check`:** `at` allocates nothing (`sampling_does_not_allocate`); `check` refuses a NaN, too much speed, a jerk spike, a moving start, a joint out of range and the wrong joint count (`check_rejects_unsafe_trajectories`).
- **Scaled limits** of 1/2, 1/4 and 1/8 double every duration; a scale outside (0, 1] fails to load: `scaled_limits_slow_every_motion`.
- **Stops** of full-speed reaches: at least 20 of 24 start in exactly the state they leave, keep the path and limits, and end sooner than going on; at most one in twenty asked for in a motion's first 60% is refused; motions slowed to a tenth stop from every state; on straight paths, from three tenths of the way along to half, they take the least time the limits allow, within 5%: `stops_brake_to_rest_along_the_path`, `motions_can_be_stopped_before_they_brake_for_their_end`, `a_straight_motion_stops_in_about_the_least_time_its_limits_allow`.
- **Stops of two arms** planned together, on one clock and on a clock each: at most one in 25 asked for in a motion's first 60% is refused, each passes through the plan's configurations, both arms at one and the same time of it, keeps the limits, and gives the velocity and acceleration its positions have; one made to brake at once, or in nanoseconds, is refused by `check`, and a `Follower` replans such a motion to where it ends: `two_arms_stop_together_along_their_checked_motion`. Motions planned around one that is being stopped keep it going, and the sweep's bounds on what a joint travels hold on its clock: `ongoing_chain_stays_flat_and_prunes_finished_tracks`.
- **Plans timed by the planner** (`PlanOptions::timed`) are on average at least 2% quicker than their paths timed by `Trajectory::time`, on a Panda and on two, start and end where the paths do, keep the limits, and sampled every 2 ms touch nothing the path does not and keep the clearance it keeps: `timed_plans_are_quicker_and_keep_the_clearance_their_paths_keep`.
- **Moving starts:** `check` with a moving start takes a start up to 1e-4 past its limits and refuses one a hundredth of an acceleration limit off; reaches replanned to their goals mid-motion at full speed succeed at least nine in ten; replans to new goals from halfway take under three times the move from rest and stay under 1.001 times every acceleration and jerk limit, sampled 4,000 times: `moving_starts_are_timed_from_their_motion_or_refused`, `reaches_replan_mid_motion_at_full_speed`, `replanning_while_moving_is_timed_about_as_fast_as_from_rest`.
- **Hand speed caps** hold, come within 10% of binding, and cost under 1.35 times what the travel needs on average; 10 cm at 5 cm/s takes 2 to 2.3 s: `hand_speed_caps_hold_and_bind`, `a_hand_speed_cap_moves_the_hand_at_that_speed`.
- **Torque limits:** a payload is timed within them, or refused where gravity alone breaks them: `a_payload_is_timed_within_the_torque_limits`, `a_payload_gravity_alone_breaks_is_refused`.
- **Joins** turn within each blend's radius, keep the limits and never finish later than their motions: `planned_motions_join_within_the_limits_alike_on_every_device`, `longer_sequences_never_finish_later_than_their_motions`.
- **Followers** re-anchor a robot held back, hold one held where no plan starts, and hand a replan over `budget + lead` after the tick that replans: `a_robot_held_far_back_is_followed_from_where_it_is`, `a_box_in_the_path_is_replanned_around_from_the_predicted_state`, `a_lead_gives_a_replan_time_to_travel_before_it_takes_over`.
- **Servo** halts before a wall without entering it, keeps the hand under its cap, and stalls only short of what it cannot reach: `servo_slows_and_halts_before_a_wall_without_entering_it`, `servo_keeps_the_hand_within_its_speed_cap`, `servo_stalls_short_of_a_target_out_of_reach_and_stays_stalled`.

## Why requests fail

- **Words:** every failure, status and contact prints as one sentence per variant, none empty, no two alike: `every_failure_status_and_contact_prints_as_words`.
- **Contacts** within 5 cm equal `evaluate`'s clearances, nearest first, alike on both devices: `contacts_name_what_each_clearance_measures`, `contacts_are_listed_for_what_each_configuration_holds`.
- **Plans** name which end collides and with what, which of the search, the spline or the time ran out, and which hand misses a pose and by how far: `plans_say_which_end_collides_and_with_what`, `plans_say_whether_the_search_the_spline_or_the_time_ran_out`, `a_pose_out_of_reach_names_the_hand_that_misses_and_by_how_far`.
- **IK:** `ik::failures` tells a pose out of reach from one reached only in collision, and a free solution found without the push can end a plan: `ik_tells_a_pose_out_of_reach_from_one_reached_only_in_collision`, `a_free_solution_found_without_the_push_can_end_a_plan`.
- **Tasks** say where and why each candidate stopped: `a_task_none_of_whose_grasps_gets_through_says_where_and_why_each_stopped`, `hands_that_cannot_meet_say_where_and_why`.

## Tool paths

- **Precision:** a 10 cm straight move stays within 1 mm and 0.01 rad of the line; corners keep it at 5 mm steps and 5 cm ones; every device follows alike: `a_straight_line_is_followed_within_its_precision`, `sharp_turns_keep_the_precision_at_any_step`, `every_device_follows_paths_alike`.
- **Stops:** an obstacle stops the motion as a `Collision`, clear of it; a pose out of reach as `Unreachable`: `an_obstacle_stops_the_motion_where_it_collides`, `poses_out_of_reach_stop_the_motion_before_them`, `the_motion_through_a_singularity_stays_on_the_line`.
- **Limits:** from 400 starts near the Panda's limits every motion keeps them; of 200 random pours at most one in fifty stops: `motions_keep_the_joint_limits`, `turning_while_moving_a_little_keeps_the_precision_without_stopping`.
- **Screws:** a frame carried about a line ends where trigonometry puts it, and a hand follows a hinge's arc within 1 mm: `a_frame_carried_about_a_screw_ends_where_trigonometry_says`, `a_hand_follows_a_screws_waypoints_within_the_precision_of_its_arc`.

## Tasks

- **Picks** return every grasp that gets through, quickest first, each moving as it does alone; the fingers may touch what they grasp and the palm may not: `the_quickest_grasp_that_gets_through_wins`, `the_fingers_may_touch_what_they_grasp_and_the_palm_may_not`.
- **Each step** runs in the world its task names, and a stop names its contacts as that world numbers them: `each_step_runs_in_the_world_its_task_names`, `a_place_names_the_object_it_sets_down_after_its_worlds_obstacles`.
- **Places** set a box down where there is room, as its grasp holds it: `a_picked_box_is_set_down_where_there_is_room`, `a_held_object_sits_in_the_hand_as_its_grasp_holds_it`, `a_place_takes_the_other_arms_where_they_wait`.
- **Finger openings:** a pick keeps the fingers as narrow as it says, and a place lets go as wide as it has room to: `a_pick_keeps_the_fingers_as_narrow_as_it_says`, `a_place_lets_go_as_wide_as_it_has_room_to`.
- **Enough and costs:** stopping at enough plans gives the plans that trying every candidate gives first; costs order the plans returned: `a_pick_stops_at_as_many_plans_as_will_do_in_its_grasps_order`, `a_handover_stops_at_as_many_plans_as_will_do_in_its_meetings_order`, `a_picks_plans_come_least_cost_first_and_the_quickest_among_equals`.
- **A held object per problem:** one call gives each problem what a device holding its object alone gives; devices on one GPU or pool fit a held object once and keep the latest 64: `each_plan_holds_its_own_object`, `each_tool_path_holds_its_own_object`, `devices_on_one_hardware_fit_a_held_object_once`.
- **Held by two hands:** IK, plans and straight moves keep the other hand within 2 mm of its grasp along each of the grasp's axes and 0.02 rad at 1 kHz, on paths timed by the planner too, and joins and followers keep both hands on it; two hands pick, carry and place a bar and a pot: `plans_carry_what_two_hands_hold_rigid_between_them`, `a_straight_move_takes_the_other_hand_along`, `two_hands_pick_carry_and_place_the_bar`, `a_hand_that_let_go_backs_off_what_the_other_holds`.
- **Touches for what a hand comes to hold:** a held cube ends at rest on a slab bit for bit as a device holding it: `a_world_lets_what_a_hand_comes_to_hold_touch_an_obstacle`.
- **Many holds in one call** (1,500 placed, 5,000 openings, 4,000 planned, 2,000 handed over) each come out as alone: `as_many_holds_as_fill_a_stack_at_once_are_placed_in_one_call`.
- **Onto, and riding on, what another hand holds:** a cube set on a held bar keeps the other arm still, rides on in the bar's hold, and is set down with it: `a_hand_sets_its_object_on_what_the_other_holds`, `what_is_set_on_a_held_thing_rides_on_it`, `what_rides_on_a_thing_set_down_is_set_down_with_it`.
- **Handing over:** transits clear the held bar at 1 kHz: `a_held_bar_is_passed_to_the_other_arm_each_hand_holding_the_other_still`, `transits_clear_the_held_bar_between_the_states_checked`.
- **Turns:** a knob ends turned with the hand; a lever's 60° swing keeps the hand within 0.55 of the precision of its arc; what it sweeps is checked against all but its `support`; a post partway stops it at `TaskStep::Turn`, saying how far: `a_knob_turned_in_place_ends_with_the_hand_and_the_knob_turned_about_the_hands_axis`, `a_lever_turned_about_its_hinge_follows_the_arc`, `what_a_turned_lever_sweeps_is_checked_against_all_but_its_support`, `a_turn_into_an_obstacle_stops_at_the_turn_and_says_how_far_it_got`, `drawer_draws_are_signed_world_translations_and_stops_report_meters`.

## Grasps

- **Grasps of shapes** lie `depth` inside, face in, close on no more than the gripper's capacity, and keep the open fingers over a floor or say why there are none: `grasps_fit_between_the_fingers_and_face_into_the_object`, `grasps_keep_the_hand_above_the_floor_or_say_why_there_are_none`.
- **The gripper:** openings convert between the closed and the loaded gap, exact at both ends; jaws slide only where the calibrated stroke says: `openings_convert_between_the_closed_and_loaded_gaps`, `parallel_jaw_motion_matches_the_calibrated_stroke_on_both_sides`, `a_hinged_jaw_converts_widths_but_does_not_slide`.
- **Grasps of a surface:** on shapes whose grasps are known, those and no others, the hand clear of neighbours and over a floor, alike on any threads, batch or device: `a_box_is_grasped_across_each_side_that_fits_and_no_other`, `faces_hold_where_the_line_between_them_is_inside_both_friction_cones`, `a_finger_is_kept_out_of_what_stands_beside_the_object`, `grasps_do_not_depend_on_the_threads_the_batch_or_the_device`.
- **Walls seen from one side:** a rim seen from above is grasped with a 1.5 cm shell and not without; shell grasps come last and change nothing else: `a_rim_seen_from_above_is_grasped_across_its_wall_with_a_shell`, `walls_seen_from_one_side_come_after_those_seen_from_both_and_change_nothing_else`.
- **Narrower fingers** leave the open hand's grasps alone and pick a box 3 cm from a wall: `fingers_that_may_come_in_narrower_leave_the_open_hands_grasps_where_they_are`, `grasps_whose_fingers_come_in_narrower_are_picked_beside_a_wall`.
- **Moments:** across a 2.5 cm bar, 2.25 cm a newton at friction 0.5 and 5 mm patches: `a_grasps_moment_about_a_line_is_what_friction_its_patches_and_a_push_give`.
- **Order:** nearest a point first, turn by turn; fingers that meet the object first come last: `grasps_near_a_point_come_nearest_first_turn_by_turn`, `grasps_whose_fingers_meet_the_object_before_their_patches_come_after_the_rest`.

## Rests and falls

- **Rests** stand where the rule says on supports whose rests are known, and nowhere else: `a_box_rests_upright_on_a_table_at_each_of_its_own_turns`, `bars_hold_what_spans_them_and_cradle_what_is_laid_between_them`, `a_slope_holds_what_lies_on_it_by_friction_or_against_a_stop`.
- **Balance:** every rest on the racks holds by forces and torques computed apart from the library: `every_rest_on_a_rack_holds_by_force_and_torque`.
- **Looking closer** finds an upright bottle's rest against a 1 cm lip where the grid finds none: `an_upright_bottle_is_found_against_the_lip_about_where_it_nearly_rests`.
- **Why none:** `Unheld` within a degree, `Tips` within half a degree of the closed form, alike alone, in a batch and on any device: `a_problem_without_rests_says_how_near_the_search_came`, `why_none_is_the_same_alone_in_a_batch_and_on_any_device_and_says_nothing_where_one_rests`.
- **Falls** let a can go wherever it fits, landing 8 cm under a pen's rim, and nowhere it could leave: `what_is_let_go_over_a_pen_falls_in_and_stays`, `what_falls_onto_something_already_in_a_pen_may_not_stay`.
- **Everywhere alike:** `rests_do_not_depend_on_the_threads_the_batch_or_the_device`, `falls_do_not_depend_on_the_threads_the_batch_or_the_device`.
- **In MuJoCo:** `scripts/validate_rests.py` lets go of each rest of `examples/surface_rests.rs` on the support as a height field. One run at 101b47e: 250 of 250 on the table and in the basket, 60 of 60 cans between the bars, 249 of 250 trays across them, 148 of 150 on the rack (those that move at the very end of the support), 224 of 224 upright bottles against the lip with a top stay.

## Perception

- **Grids from depth** reproduce the table under each occlusion rule; the GPU builds exactly the CPU's grids from points and maps, and classifies a 640×480 image with at most 0.05% of voxels differing: `depth_images_of_any_resolution_become_grids`, `every_device_builds_the_same_grids_from_occupancy`, `every_device_classifies_depth_images_alike`.
- **Maps** keep what stays and clear a ball seen through three times: `fused_maps_keep_what_stays_and_clear_what_leaves`.
- **The robot's mask** frees the arm and what it holds and keeps what stands in front: `robot_masking_drops_the_arm_and_keeps_what_is_around_it`, `a_camera_the_hand_carries_keeps_what_it_sees_past_the_hand`, `a_mask_leaves_out_what_a_hand_holds`.
- **Filtered images:** a wall turned 78° keeps every reading, one turned 82° loses those with a neighbour each side; at two deviations of 1 cm noise a 2.9 cm step 2 m off stays and a 3.15 cm one goes: `a_reading_between_two_surfaces_is_left_out`, `a_filtered_image_puts_nothing_in_mid_air`.
- **Shapes and bands in the mask** flag exactly what a check of every pixel against every shape, or every pair, says: `a_mask_flags_the_readings_within_the_margin_of_a_shape`, `what_a_caller_holds_as_a_shape_is_left_out_of_a_map`, `a_band_flags_exactly_the_readings_behind_a_thing_of_a_flag`, `a_band_keeps_what_stands_on_a_held_table_at_any_band`.
- **Which shape a point lies on:** the nearest within its reach, the first of equals: `points_lie_on_the_nearest_shape_within_their_reach`.
- **Marking space and parts:** `free` and `clear` mark exactly the voxels within the margin; a part holds the voxels that reach into its region and no others; a region past 2^26 points or a diagonal of 4,096 voxels is refused: `a_caller_marks_space_free_or_no_longer_known`, `a_part_of_a_map_is_an_object_as_seen_into`, `a_maps_occupied_voxels_are_found_wherever_they_lie_in_a_stride`.
- **One image decides:** one look fills or frees what five said otherwise; the GPU's map differs in at most one voxel in 2,000: `one_image_decides_what_it_sees`, `what_one_image_does_not_see_keeps_what_it_was`.
- **What a fuse visits** on the CPU is every voxel it can change and no other: `a_rows_span_holds_every_voxel_that_projects_into_the_image`, `a_fuse_changes_only_what_the_image_sees_and_the_mask_frees`.

## Robots

- **Kinematics:** URDF forward kinematics matches Franka's DH parameters to 1e-5; mimic joints follow their leader within its shrunk limits: `fk_matches_franka_dh_parameters`, `mimic_joints_follow_their_leader`, `mimic_limits_and_velocities_constrain_the_leader`.
- **Loading:** collision models round-trip, SRDF pairs go unchecked, and every test arm plans 12 of 12 tabletop motions on CPU and GPU: `collision_models_round_trip_through_files`, `srdf_disabled_pairs_are_not_checked`, `every_test_arm_loads_spherizes_and_plans`, `a_robot_mounted_on_a_table_is_not_in_collision_with_it`.
- **Fitted spheres** contain the link surfaces, are deterministic, and reach at most twice their link's scaled tolerance; a named tolerance is kept, and a budget too small for it is refused with the one that fits: `fitted_spheres_contain_the_link_surfaces`, `fitting_is_deterministic`, `spheres_reach_at_most_twice_their_scaled_tolerance`, `a_named_tolerance_is_kept_and_the_links_not_named_share_what_is_left`.
- **Spheres, tips and reach:** `reach` bounds every sphere and stays within 12% of the farthest found: `reach_bounds_every_sphere_and_stays_near_the_farthest_one`, `a_hands_tip_is_how_far_its_spheres_reach_past_its_frame`.
- **What a hand can reach:** no pose within 0.999 of IK's tolerances of a reachable one is ruled out: `an_outer_reach_bound_keeps_fk_poses_and_accounts_for_ik_tolerance`.
- **Frames the options add** compose with their parent and are refused by name when malformed: `a_frame_the_options_add_is_a_hands_frame_where_named`, `frames_are_refused_by_name`.
- **`Robot::qualify`** reports the fit's own overhang to a tenth of a millimetre, and what ignored pairs' meshes can do: `qualification_measures_how_the_spheres_fit_each_link`, `a_pair_ignored_for_overlapping_at_rest_is_reported_meeting`.
- **A limit on overhang** holds every sphere, fitted or given, and `gap` measures what it leaves: `spheres_held_to_an_overhang_reach_no_farther_and_the_gap_says_what_they_leave`, `a_limit_on_overhang_holds_supplied_models_and_names_what_it_refuses`.
- **Held objects' spheres** cover all of the object within its tolerance whatever the budget; a plate held within 4 mm passes a neighbour 6 mm away: `a_held_objects_spheres_hold_all_of_it`, `held_cuboids_cover_every_thickness_regime_and_boundary`, `a_held_plate_passes_a_neighbor_a_few_millimeters_away_with_finer_spheres`.
- **Attaching and relocking:** devices from `with_robot` check as a device made for the new robot, in worlds already uploaded; joints locked when the model was fitted stay: `devices_for_an_attached_robot_plan_in_worlds_already_uploaded`, `a_relocked_robot_collides_where_one_loaded_there_does`, `joints_locked_when_the_model_was_fitted_stay_there`, `attaching_leaves_the_calling_thread_out_of_rayon`.
- **Touch links:** `add_always_touching` adds a touch for the SO-101's link just above its base, and plans from rest solve only with it: `links_that_touch_their_table_in_every_configuration_are_found`, `fingers_named_in_the_options_are_the_hands_fingers`.
- **MJCF:** Menagerie's Panda matches the URDF Panda to 1e-5, its UR5e up to per-link offsets within 3 mm: `menagerie_panda_matches_the_urdf_panda`, `menagerie_ur5e_matches_the_urdf_ur5e_up_to_frame_offsets`, `mjcf_follows_mujoco_conventions`. Against MuJoCo itself (`scripts/validate_mjcf.py`, run by `python/tests/test_mujoco.py`): link and hand-frame poses within 1e-5 m and 1e-5 rad at 200 configurations; every geom within its link's spheres plus the fit's tolerance; plans touch nothing at 200 Hz; every pair MuJoCo has in contact at 2,000 configurations is listed on the UR5e. On the two-armed robot, the misses of pairs the fit never saw touch are a known failure (`KNOWN` in the test).
- **OpenUSD:** newton-assets' UR5e matches its MJCF exactly and the Franka converted from our URDF matches it to 1e-5: `usd_follows_physics_conventions`, `newton_ur5e_matches_the_mjcf_it_was_converted_from`, `franka_usd_converted_from_our_urdf_matches_it`. `scripts/validate_usd.py` passes where each body lies within 1e-5 of `usd-core`'s; the 2F-85 fails it, as the script leaves open the four-bars batchplan closes.

## Demonstrations and export

- **Pick-and-place:** 6 of 6 tabletop tasks on each device, the box set down within 3 mm of its pose; over 64 tasks the joints travel under 13.5 rad in the median episode: `boxes_are_picked_up_carried_and_set_down_where_asked`, `episodes_stay_on_one_arm_configuration`.
- **Handovers:** at least 6 of 8 between two Pandas, the block within 3 mm of its place: `blocks_are_handed_from_one_hand_to_the_other`.
- **Exporters:** NumPy round-trips; LeRobot v3.0 metadata is consistent across files; each grid is written once: `npy_export_round_trips_the_demonstrations`, `export_writes_a_consistent_v3_dataset`, `large_exports_spread_frames_and_episode_metadata_over_files`, `exports_write_each_grid_once`.

## Embedding

- **Threads:** a one-thread CPU device works on its one thread; a busy global pool does not hold up GPU plans: `a_one_thread_device_works_on_its_one_thread`, `a_busy_global_pool_does_not_hold_up_gpu_plans`.
- **Allocations:** `plan` allocates at most 8 times per problem on the calling thread: `batches_build_their_searches_on_the_threads_that_run_them`.
- **Time budgets:** a 1 ms budget returns within one more chunk of work; these tests hold one lock, since other tests' threads swing wall-clock times past the slack: `a_tiny_time_budget_returns_after_at_most_one_more_chunk`, `the_search_keeps_the_time_budget`.
- **Errors** have their documented kinds, and adapters below the required limits are refused with the reason: `unknown_adapter_is_a_clear_error`, `baseline_webgpu_limits_are_rejected_with_the_reason`, `load_errors_name_the_problem`.
