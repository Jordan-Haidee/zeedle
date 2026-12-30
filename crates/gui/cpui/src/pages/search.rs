//! Search: an underlined query field and scored results.

use cpui::{Style, Ui};

use crate::{
    app::App,
    components::{Lucide, lucide},
    i18n::tr,
};

impl App {
    pub fn search_page(&mut self, ui: &mut Ui<'_>) {
        let p = Self::palette(ui);
        let language = self.language;
        let placeholder = tr(language, "Search songs or artists...");
        let results = self.search_order();
        let results_template = tr(language, "{count} results found");
        let empty_label = tr(language, "Type to search your music");

        let response = ui
            .container(Style::column().fill())
            .children_with_response(|ui| {
                ui.row().h(40).w_fill().px(12).items_center().children(|ui| {
                    ui.row().ml(3).mr(2).h(24).w_fill().items_center().rounded(3).children(|ui| {
                        ui.row().h(24).w_fill().px(4).items_center().children(|ui| {
                            let field = ui
                                .text_input(&mut self.query)
                                .unframed()
                                .placeholder(placeholder)
                                .h(24)
                                .w_fill()
                                .response();
                            self.text_focused |= field.focused();
                        });
                        if !self.query.is_empty() {
                            let clear = ui
                                .row()
                                .mr(6)
                                .p(3)
                                .rounded(3)
                                .hover(|s| s.bg(p.hover))
                                .children_with_response(|ui| {
                                    lucide(ui, Lucide::X, 14.0, p.text_tertiary);
                                })
                                .1;
                            if clear.clicked() {
                                self.query.clear();
                            }
                        }
                        ui.container(
                            Style::default()
                                .absolute()
                                .left(0)
                                .right(0)
                                .bottom(0)
                                .h(2)
                                .bg(p.primary),
                        );
                    });
                });
                let has_query = !self.query.is_empty();
                if has_query {
                    ui.row().h(26).w_fill().px(12).items_center().children(|ui| {
                        ui.text(results_template.replace("{count}", &results.len().to_string()))
                            .text_size(12.0)
                            .text_color(p.text_tertiary);
                    });
                }
                if has_query {
                    self.song_rows(ui, &results, false);
                } else {
                    ui.container(Style::column().fill().items_center().justify_center().gap(8))
                        .children(|ui| {
                            lucide(ui, Lucide::Search, 44.0, p.text_tertiary);
                            ui.text(empty_label).text_size(14.0).text_color(p.text_tertiary);
                        });
                }
            })
            .1;

        if response.clicked()
            && let Some((_, y)) = ui.pointer()
            && y - response.rect().y >= 40.0
        {
            ui.clear_focus();
        }
    }
}
