//! Each different set of fingers needs its own collision model.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use batchplan::{CandidateStop, ToolPathStop};

use super::arm::Arm;
use super::cell::Layout;
use super::motion::Cycle;
use super::{record, task};
use crate::Args;

fn result(c: &Cycle) -> String {
    let Some(failure) = &c.stop else {
        return format!("{:.2} s", c.current().time);
    };
    let part = &c.cell.parts[c.part].name;
    if let Some((link, id)) = c.interference() {
        let fixture = c.cell.fixed[id].name.as_deref().unwrap_or("fixture");
        return format!(
            "{part} / {link} hits the {fixture} during {}",
            failure.step()
        );
    }
    match failure.candidates.first() {
        Some(CandidateStop::Reach(ToolPathStop::Unreachable { .. })) => {
            let operation = if c.load.is_some() {
                "release"
            } else {
                "pickup"
            };
            format!("{part} / {operation} out of reach")
        }
        Some(CandidateStop::Transit(why)) => format!("{part} / transit failed ({why})"),
        _ => format!("{part} / {failure}"),
    }
}

pub fn run(args: Args, name: &'static str, layouts: &[Layout]) -> Result<()> {
    let count = args.count.unwrap_or(layouts.len());
    ensure!(
        (1..=layouts.len()).contains(&count),
        "choose 1 to {} layouts, got {count}",
        layouts.len()
    );
    let mut groups = BTreeMap::<u8, Vec<usize>>::new();
    for (i, layout) in layouts[..count].iter().enumerate() {
        groups.entry(layout.fingers()?).or_default().push(i);
    }
    let rec = args.recording(name)?;
    let offsets = crate::grid(count, 0.96);
    let mut rows = vec![String::new(); count];
    let mut titles = vec![String::new(); count];
    for (finger_mm, indices) in groups {
        let arm = Arm::try_new(&args, finger_mm)?;
        let mut cycles: Vec<Cycle> = indices
            .iter()
            .map(|&i| Cycle::new(&arm, layouts[i].build()))
            .collect();
        task::plan(&arm, &mut cycles)?;
        let results = indices.into_iter().zip(&cycles);
        for (i, c) in results {
            let result = result(c);
            rows[i] = format!("{}    {}    —    {result}", i + 1, c.cell.label);
            let short = match &c.stop {
                Some(_) => format!("{} blocked", c.cell.parts[c.part].name),
                None => result,
            };
            titles[i] = format!("{}   /   {short}", c.cell.label);
            record::log(&rec, offsets[i], &arm, c, i)?;
        }
    }
    let summary = rows.join("\n\n");
    println!("{summary}");
    let report = format!(
        "## {name} / layout comparison\n\n{summary}\n\n\
         Durations include the return home. Blocked cases show a single diagnostic pose.\n\n\
         Known part poses and rigid grasps. Rose marks a colliding link and fixture."
    );
    rec.log_static("layouts", &rerun::TextDocument::from_markdown(report))?;
    views(&rec, &titles)?;
    Ok(())
}

/// Each viewport has its own camera. Zoom in on a single nest without losing the comparison.
fn views(rec: &rerun::RecordingStream, titles: &[String]) -> Result<()> {
    use rerun::blueprint::{self, components};
    let mut cells = vec![];
    let mut tools = vec![];
    for (i, title) in titles.iter().enumerate() {
        let root = format!("world/cell_{}", i + 1);
        let view = || blueprint::Spatial3DView::new(title).with_origin(root.as_str());
        cells.push(view().into());
        tools.push(
            view()
                .with_contents([
                    "$origin/nest",
                    "$origin/parts/**",
                    "$origin/arm/wrist/**",
                    "$origin/arm/front_jaw/**",
                    "$origin/arm/back_jaw/**",
                    "$origin/arm/dispenser/**",
                ])
                .into(),
        );
    }
    let tabs = blueprint::Tabs::new([
        blueprint::Grid::new(cells).with_name("Workcells").into(),
        blueprint::Grid::new(tools).with_name("Tooling").into(),
        blueprint::TextDocumentView::new("Results")
            .with_origin("layouts")
            .into(),
    ]);
    let collapsed = components::PanelState::Collapsed;
    let layout = blueprint::Blueprint::new(tabs)
        .with_blueprint_panel(blueprint::BlueprintPanel::from_state(collapsed))
        .with_selection_panel(blueprint::SelectionPanel::from_state(collapsed))
        .with_time_panel(
            blueprint::TimePanel::new()
                .with_timeline("time")
                .with_state(collapsed)
                .with_play_state(components::PlayState::Playing)
                .with_loop_mode(components::LoopMode::All),
        );
    layout.send(rec, blueprint::BlueprintActivation::default())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Args, Layout};

    #[test]
    fn invalid_fingers_cannot_select_the_vacuum_tool_or_make_a_negative_shank() {
        for finger_mm in [0, 1] {
            let layouts = [
                Layout::Connectors {
                    feed_mm: 0,
                    finger_mm,
                    guide_mm: 40,
                },
                Layout::Chassis {
                    feed_mm: 0,
                    divider_mm: 0,
                },
            ];
            let args = Args {
                count: None,
                gpu: false,
                cpu: true,
                // An invalid path so a regression cannot launch the viewer.
                save: Some(Default::default()),
            };
            let error = super::run(args, "assembly", &layouts).unwrap_err();
            assert!(
                error.to_string().contains(&format!("got {finger_mm} mm")),
                "reject the invalid tool before opening a recording, got {error}"
            );
        }
    }
}
