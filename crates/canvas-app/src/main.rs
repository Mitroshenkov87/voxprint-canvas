use std::env;

use canvas_core::Settings;
use canvas_models::MODEL_PACK_ID;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Run,
    Help,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut args = args.into_iter();
    match args.next().as_deref() {
        None => Ok(Command::Run),
        Some("-h" | "--help") if args.next().is_none() => Ok(Command::Help),
        Some(argument) => Err(format!("unknown argument: {argument}")),
    }
}

fn print_help() {
    println!("voxprint-canvas 0.2.0-draft");
    println!("Model pack: {MODEL_PACK_ID}");
    println!("UI: planned on craft-ui");
}

fn main() {
    match parse_args(env::args().skip(1)) {
        Ok(Command::Help) => print_help(),
        Ok(Command::Run) => {
            let _settings = Settings::default();
            todo!("launch the craft-ui canvas shell")
        }
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    }
}
