//! The gallery: the sortable song table and the player.

use cpui::{Style, Ui};

use crate::app::App;

impl App {
    pub fn gallery_page(&mut self, ui: &mut Ui<'_>) {
        ui.container(Style::column().fill()).children(|ui| {
            self.song_table_header(ui);
            let order = self.displayed_order();
            self.song_rows(ui, &order, true);
        });
    }
}
